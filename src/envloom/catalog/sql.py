"""SQLAlchemy Core implementation of the :class:`~envloom.catalog.Catalog` (D-26).

SQLite (WAL mode) is the default; PostgreSQL needs ``envloom[postgres]``. Other SQLAlchemy dialects
work through generic fallbacks (no dialect-specific feature without one). Writes use bulk,
chunked statements so pools of 10^5 to 10^6 units load quickly.
"""

import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

import sqlalchemy as sa
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import ArgumentError, NoSuchModuleError
from sqlalchemy.pool import StaticPool

from envloom.catalog.tables import CatalogTables, make_tables
from envloom.errors import ConfigError, NotFoundError, SessionError, SessionLeaseError
from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import SessionRecord
from envloom.schemas.task import Task, TaskStatus
from envloom.schemas.unit import Unit, UnitStatus

__all__ = ["SqlCatalog", "expand_catalog_url"]

_log = logging.getLogger(__name__)
_MIGRATIONS = Path(__file__).resolve().parent / "migrations"
#: Rows per statement. Stays below SQLite's bound-parameter limit for our widest table.
_CHUNK = 500
_T = TypeVar("_T")


def expand_catalog_url(url: str, workspace: str) -> str:
    """Replace ``{workspace}`` in a catalog URL with the workspace location.

    Raises:
        ConfigError: If the URL uses ``{workspace}`` with a SQLite database but the workspace is
            not a local directory (SQLite files cannot live in an object store).
    """
    if "{workspace}" not in url:
        return url
    if "://" in workspace and not workspace.startswith("file://"):
        raise ConfigError(
            f"the catalog URL {url!r} places the database inside the workspace, but the workspace "
            f"{workspace!r} is not local; set backends.catalog.url (e.g. a PostgreSQL URL)"
        )
    path = workspace.removeprefix("file://")
    return url.replace("{workspace}", str(Path(path).expanduser().resolve()))


def _chunks(items: Sequence[_T], size: int = _CHUNK) -> Iterator[Sequence[_T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _normalize_url(url: str) -> sa.URL:
    try:
        parsed = sa.make_url(url)
    except ArgumentError as exc:
        raise ConfigError(f"invalid catalog URL: {exc}") from None
    # A bare "postgresql://" would select psycopg2; envloom[postgres] installs psycopg 3.
    if parsed.drivername in {"postgresql", "postgres"}:
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed


class SqlCatalog:
    """Catalog backed by a SQL database through SQLAlchemy Core.

    Catalog factories are called as ``factory(url=<expanded catalog URL>, **options)``.

    Several catalogs can share one database: each uses its own **table prefix** and/or
    **schema** (``docs/17`` §6 E-03), including its own Alembic version table.

    Args:
        url: SQLAlchemy URL, e.g. ``sqlite:////abs/ws/catalog.sqlite`` or
            ``postgresql://user@host/db``. Keep passwords out of it when it is configuration;
            pass ``password`` instead.
        echo: Log every SQL statement (debugging).
        db_schema: Database schema holding the tables (created by :meth:`migrate` if missing).
            Not supported on SQLite; use ``table_prefix`` there.
        table_prefix: Prefix of every table and index name, e.g. ``"ws_a_"``.
        password: Database password for this catalog only (overrides one in ``url``). Never
            stored or logged. Without it, drivers fall back to their own sources (e.g.
            ``PGPASSWORD``).
    """

    def __init__(
        self,
        url: str,
        *,
        echo: bool = False,
        db_schema: str | None = None,
        table_prefix: str = "",
        password: str | None = None,
    ) -> None:
        parsed = _normalize_url(url)
        if password is not None:
            parsed = parsed.set(password=password)
        self.url = parsed.render_as_string(hide_password=True)
        if db_schema is not None and parsed.get_backend_name() == "sqlite":
            raise ConfigError(
                "SQLite catalogs have no schemas; scope the catalog with "
                "backends.catalog.table_prefix instead of db_schema"
            )
        self._t: CatalogTables = make_tables(table_prefix, db_schema)
        kwargs: dict[str, Any] = {"echo": echo}
        if parsed.get_backend_name() == "sqlite":
            database = parsed.database or ""
            in_memory = database in {"", ":memory:"} or database.startswith("file::memory:")
            kwargs["connect_args"] = {"timeout": 30, "check_same_thread": False}
            if in_memory:
                kwargs["poolclass"] = StaticPool  # one shared connection keeps the data alive
            else:
                Path(database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        try:
            self._engine: Engine = sa.create_engine(parsed, **kwargs)
        except (NoSuchModuleError, ImportError) as exc:
            hint = " (install envloom[postgres])" if "postgres" in parsed.drivername else ""
            raise ConfigError(f"no database driver for {self.url}{hint}: {exc}") from None
        if self._engine.dialect.name == "sqlite":
            sa.event.listen(self._engine, "connect", _sqlite_pragmas)

    @property
    def tables(self) -> CatalogTables:
        """This catalog's tables (prefix and schema applied)."""
        return self._t

    @property
    def engine(self) -> Engine:
        """The SQLAlchemy engine (for catalog-package code and migrations only)."""
        return self._engine

    def close(self) -> None:
        """Release pooled connections."""
        self._engine.dispose()

    # --- schema ---
    def migrate(self) -> None:
        """Run the shipped Alembic migrations up to the newest revision (idempotent).

        Creates the catalog's schema first if it has one and the database supports schemas.
        """
        cfg = AlembicConfig()
        cfg.set_main_option("script_location", str(_MIGRATIONS))
        with self._engine.begin() as conn:
            if self._t.schema is not None:
                conn.execute(sa.schema.CreateSchema(self._t.schema, if_not_exists=True))
            cfg.attributes["connection"] = conn
            cfg.attributes["tables"] = self._t
            command.upgrade(cfg, "head")
        _log.debug("catalog %s (scope %r) migrated to head", self.url, self._scope_label())

    def _scope_label(self) -> str:
        schema = f"{self._t.schema}." if self._t.schema else ""
        return f"{schema}{self._t.prefix}*"

    # --- repos ---
    def upsert_repo(self, profile: RepoProfile) -> None:
        """Insert or replace a repository profile."""
        with self._engine.begin() as conn:
            _upsert(conn, self._t.repos, [_repo_row(profile)], "repo_id")

    def get_repo(self, repo_id: str) -> RepoProfile:
        """Return a profile."""
        with self._engine.connect() as conn:
            record = conn.execute(
                sa.select(self._t.repos.c.record).where(self._t.repos.c.repo_id == repo_id)
            ).scalar_one_or_none()
        if record is None:
            raise NotFoundError(f"unknown repo {repo_id!r}")
        return RepoProfile.model_validate_json(record)

    def list_repos(self, *, status: RepoStatus | None = None) -> list[RepoProfile]:
        """Repositories, optionally filtered by status, sorted by ``repo_id``."""
        query = sa.select(self._t.repos.c.record).order_by(self._t.repos.c.repo_id)
        if status is not None:
            query = query.where(self._t.repos.c.status == status)
        with self._engine.connect() as conn:
            return [RepoProfile.model_validate_json(r) for r in conn.execute(query).scalars()]

    def set_repo_status(
        self, repo_id: str, status: RepoStatus, *, holdout: bool | None = None
    ) -> None:
        """Update a repository's status (and optionally its holdout flag)."""
        with self._engine.begin() as conn:
            record = conn.execute(
                sa.select(self._t.repos.c.record)
                .where(self._t.repos.c.repo_id == repo_id)
                .with_for_update()
            ).scalar_one_or_none()
            if record is None:
                raise NotFoundError(f"unknown repo {repo_id!r}")
            update: dict[str, object] = {"status": status}
            if holdout is not None:
                update["holdout"] = holdout
            profile = RepoProfile.model_validate_json(record).model_copy(update=update)
            conn.execute(
                sa.update(self._t.repos)
                .where(self._t.repos.c.repo_id == repo_id)
                .values(**_repo_row(profile))
            )

    # --- units ---
    def upsert_units(self, units: Sequence[Unit]) -> None:
        """Insert or replace units (keyed by ``unit_id``) in bulk."""
        rows = list({u.unit_id: _unit_row(u) for u in units}.values())
        if not rows:
            return
        with self._engine.begin() as conn:
            _upsert(conn, self._t.units, rows, "unit_id")

    def get_units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Return units in the order requested."""
        found: dict[str, str] = {}
        wanted = sorted(set(unit_ids))
        with self._engine.connect() as conn:
            for chunk in _chunks(wanted):
                query = sa.select(self._t.units.c.unit_id, self._t.units.c.record).where(
                    self._t.units.c.unit_id.in_(chunk)
                )
                found.update((str(uid), str(rec)) for uid, rec in conn.execute(query))
        missing = [u for u in wanted if u not in found]
        if missing:
            raise NotFoundError(f"unknown units: {', '.join(missing[:20])}")
        parsed = {uid: Unit.model_validate_json(rec) for uid, rec in found.items()}
        return [parsed[u] for u in unit_ids]

    def list_units(
        self,
        *,
        repo_id: str | None = None,
        family: str | None = None,
        status: UnitStatus | None = None,
    ) -> list[Unit]:
        """Units matching all given filters, sorted by ``unit_id``."""
        query = sa.select(self._t.units.c.record).order_by(self._t.units.c.unit_id)
        if repo_id is not None:
            query = query.where(self._t.units.c.repo_id == repo_id)
        if family is not None:
            query = query.where(self._t.units.c.family == family)
        if status is not None:
            query = query.where(self._t.units.c.status == status)
        with self._engine.connect() as conn:
            return [Unit.model_validate_json(r) for r in conn.execute(query).scalars()]

    def count_units(
        self,
        *,
        repo_id: str | None = None,
        family: str | None = None,
        status: UnitStatus | None = None,
    ) -> int:
        """Number of units matching all given filters (without loading them)."""
        query = sa.select(sa.func.count()).select_from(self._t.units)
        if repo_id is not None:
            query = query.where(self._t.units.c.repo_id == repo_id)
        if family is not None:
            query = query.where(self._t.units.c.family == family)
        if status is not None:
            query = query.where(self._t.units.c.status == status)
        with self._engine.connect() as conn:
            return int(conn.execute(query).scalar_one())

    # --- tasks ---
    def upsert_task(self, task: Task) -> None:
        """Insert or replace a materialized task record."""
        row = {
            "task_id": task.task_id,
            "variant_id": task.variant_id,
            "status": task.status,
            "materialized_at": task.materialized_at,
            "record": task.model_dump_json(),
        }
        with self._engine.begin() as conn:
            _upsert(conn, self._t.tasks, [row], "task_id")

    def get_task(self, task_id: str) -> Task:
        """Return a task record."""
        with self._engine.connect() as conn:
            record = conn.execute(
                sa.select(self._t.tasks.c.record).where(self._t.tasks.c.task_id == task_id)
            ).scalar_one_or_none()
        if record is None:
            raise NotFoundError(f"unknown task {task_id!r}")
        return Task.model_validate_json(record)

    def find_task(self, variant_id: str) -> Task | None:
        """The most recently materialized task of a variant, if any."""
        query = (
            sa.select(self._t.tasks.c.record)
            .where(self._t.tasks.c.variant_id == variant_id)
            .order_by(self._t.tasks.c.materialized_at.desc(), self._t.tasks.c.task_id)
            .limit(1)
        )
        with self._engine.connect() as conn:
            record = conn.execute(query).scalar_one_or_none()
        return None if record is None else Task.model_validate_json(record)

    def list_tasks(self, *, status: TaskStatus | None = None) -> list[Task]:
        """Materialized tasks, optionally filtered by status, sorted by ``task_id``."""
        query = sa.select(self._t.tasks.c.record).order_by(self._t.tasks.c.task_id)
        if status is not None:
            query = query.where(self._t.tasks.c.status == status)
        with self._engine.connect() as conn:
            return [Task.model_validate_json(r) for r in conn.execute(query).scalars()]

    # --- sessions and leases (docs/17 §6 E-05, E-06) ---
    def create_session(self, record: SessionRecord) -> None:
        """Index a new session.

        Raises:
            SessionError: If a session with the same name exists.
        """
        t = self._t.sessions
        with self._engine.begin() as conn:
            taken = conn.execute(
                sa.select(t.c.session_id).where(t.c.name == record.name)
            ).scalar_one_or_none()
            if taken is not None:
                raise SessionError(f"a session named {record.name!r} already exists ({taken})")
            conn.execute(
                sa.insert(t).values(
                    session_id=record.session_id,
                    name=record.name,
                    status="open",
                    created_at=record.created_at,
                    record=record.model_dump_json(),
                )
            )

    def find_session(self, name: str) -> SessionRecord | None:
        """The session called ``name``, if any."""
        t = self._t.sessions
        with self._engine.connect() as conn:
            record = conn.execute(
                sa.select(t.c.record).where(t.c.name == name)
            ).scalar_one_or_none()
        return None if record is None else SessionRecord.model_validate_json(record)

    def list_sessions(self) -> list[SessionRecord]:
        """All sessions, sorted by name."""
        t = self._t.sessions
        with self._engine.connect() as conn:
            rows = conn.execute(sa.select(t.c.record).order_by(t.c.name)).scalars()
            return [SessionRecord.model_validate_json(r) for r in rows]

    def set_session_status(self, session_id: str, status: str) -> None:
        """Record a session's lifecycle status (``open``, ``closed``, ...)."""
        t = self._t.sessions
        with self._engine.begin() as conn:
            result = conn.execute(
                sa.update(t).where(t.c.session_id == session_id).values(status=status)
            )
            if result.rowcount == 0:
                raise NotFoundError(f"unknown session {session_id!r}")

    def acquire_session_lease(self, session_id: str, holder: str, ttl_s: float) -> datetime:
        """Take the lease if it is free, expired or already ours; returns its expiry (UTC).

        Raises:
            SessionLeaseError: If another holder has an unexpired lease.
            NotFoundError: If the session is unknown.
        """
        t = self._t.sessions
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_s)
        with self._engine.begin() as conn:
            # One conditional UPDATE: atomic on every SQL database, so two writers never both win.
            result = conn.execute(
                sa.update(t)
                .where(t.c.session_id == session_id)
                .where(
                    sa.or_(
                        t.c.lease_holder.is_(None),
                        t.c.lease_holder == holder,
                        t.c.lease_expires_at < now,
                    )
                )
                .values(lease_holder=holder, lease_expires_at=expires, heartbeat_at=now)
            )
            if result.rowcount == 1:
                return expires
            row = conn.execute(
                sa.select(t.c.lease_holder, t.c.lease_expires_at).where(
                    t.c.session_id == session_id
                )
            ).one_or_none()
        if row is None:
            raise NotFoundError(f"unknown session {session_id!r}")
        until = _aware(row[1])
        when = until.isoformat() if until else "?"
        raise SessionLeaseError(
            f"session {session_id} is held by {row[0]!r} until {when}; close it there, or wait "
            "until the lease expires"
        )

    def renew_session_lease(self, session_id: str, holder: str, ttl_s: float) -> datetime:
        """Extend ``holder``'s lease (heartbeat); returns the new expiry.

        Raises:
            SessionLeaseError: If ``holder`` does not hold the lease any more.
        """
        t = self._t.sessions
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_s)
        with self._engine.begin() as conn:
            result = conn.execute(
                sa.update(t)
                .where(t.c.session_id == session_id)
                .where(t.c.lease_holder == holder)
                .values(lease_expires_at=expires, heartbeat_at=now)
            )
        if result.rowcount != 1:
            raise SessionLeaseError(f"lost the lease of session {session_id} ({holder!r})")
        return expires

    def release_session_lease(self, session_id: str, holder: str) -> None:
        """Give the lease up (no effect if ``holder`` does not hold it)."""
        t = self._t.sessions
        with self._engine.begin() as conn:
            conn.execute(
                sa.update(t)
                .where(t.c.session_id == session_id)
                .where(t.c.lease_holder == holder)
                .values(lease_holder=None, lease_expires_at=None)
            )

    def session_lease(self, session_id: str) -> tuple[str | None, datetime | None]:
        """Current ``(holder, expires_at)`` of a session's lease."""
        t = self._t.sessions
        with self._engine.connect() as conn:
            row = conn.execute(
                sa.select(t.c.lease_holder, t.c.lease_expires_at).where(
                    t.c.session_id == session_id
                )
            ).one_or_none()
        if row is None:
            raise NotFoundError(f"unknown session {session_id!r}")
        return (None if row[0] is None else str(row[0])), _aware(row[1])

    # --- observations ---
    def add_rollouts(self, results: Sequence[RolloutResult]) -> None:
        """Append rollout results; a ``rollout_id`` already stored (or repeated) is ignored."""
        unique: dict[str, RolloutResult] = {}
        for r in results:
            unique.setdefault(r.rollout_id, r)
        if not unique:
            return
        with self._engine.begin() as conn:
            existing: set[str] = set()
            for chunk in _chunks(list(unique)):
                existing.update(
                    conn.execute(
                        sa.select(self._t.rollouts.c.rollout_id).where(
                            self._t.rollouts.c.rollout_id.in_(chunk)
                        )
                    ).scalars()
                )
            new = [r for rid, r in unique.items() if rid not in existing]
            if not new:
                return
            _insert_ignore(
                conn,
                self._t.rollouts,
                [
                    {
                        "rollout_id": r.rollout_id,
                        "task_id": r.task_id,
                        "policy_version": r.policy_version,
                        "record": r.model_dump_json(),
                    }
                    for r in new
                ],
                ["rollout_id"],
            )
            obs = {
                (r.rollout_id, u.unit_id): {
                    "rollout_id": r.rollout_id,
                    "unit_id": u.unit_id,
                    "task_id": r.task_id,
                    "policy_version": r.policy_version,
                    "outcome": u.outcome,
                    "infra_error": r.infra_error,
                    "is_eval_only": r.is_eval_only,
                }
                for r in new
                for u in r.units
            }
            if obs:
                _insert_ignore(
                    conn, self._t.observations, list(obs.values()), ["rollout_id", "unit_id"]
                )

    def list_rollouts(
        self, *, task_id: str | None = None, policy_version: str | None = None
    ) -> list[RolloutResult]:
        """Rollouts matching all given filters, in insertion order."""
        query = sa.select(self._t.rollouts.c.record).order_by(self._t.rollouts.c.seq)
        if task_id is not None:
            query = query.where(self._t.rollouts.c.task_id == task_id)
        if policy_version is not None:
            query = query.where(self._t.rollouts.c.policy_version == policy_version)
        with self._engine.connect() as conn:
            return [RolloutResult.model_validate_json(r) for r in conn.execute(query).scalars()]

    def iter_observations(
        self, *, policy_version: str | None = None
    ) -> Iterator[tuple[str, str, str, str]]:
        """``(policy_version, task_id, unit_id, outcome)`` of learnable unit outcomes.

        Infra errors are excluded (D-18). Ordered by rollout insertion, then unit ID.
        """
        query = (
            sa.select(
                self._t.observations.c.policy_version,
                self._t.observations.c.task_id,
                self._t.observations.c.unit_id,
                self._t.observations.c.outcome,
            )
            .join(
                self._t.rollouts, self._t.rollouts.c.rollout_id == self._t.observations.c.rollout_id
            )
            .where(self._t.observations.c.infra_error.is_(False))
            .order_by(self._t.rollouts.c.seq, self._t.observations.c.unit_id)
        )
        if policy_version is not None:
            query = query.where(self._t.observations.c.policy_version == policy_version)
        with self._engine.connect() as conn:
            for pv, tid, uid, outcome in conn.execute(query):
                yield str(pv), str(tid), str(uid), str(outcome)


def _aware(value: object) -> datetime | None:
    # SQLite returns naive datetimes; every timestamp envloom writes is UTC.
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cursor = dbapi_conn.cursor()
    try:
        # WAL lets readers proceed while one writer commits; NORMAL sync is safe under WAL.
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
    finally:
        cursor.close()


def _repo_row(profile: RepoProfile) -> dict[str, object]:
    return {
        "repo_id": profile.repo_id,
        "name": profile.name,
        "status": profile.status,
        "holdout": profile.holdout,
        "visibility": profile.visibility,
        "record": profile.model_dump_json(),
    }


def _unit_row(unit: Unit) -> dict[str, object]:
    return {
        "unit_id": unit.unit_id,
        "repo_id": unit.repo_id,
        "family": unit.family,
        "status": unit.status,
        "kind": unit.kind,
        "observability": unit.observability,
        "record": unit.model_dump_json(),
    }


def _dialect_insert(conn: Connection) -> Any:
    name = conn.dialect.name
    if name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        return sqlite_insert
    if name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        return pg_insert
    return None


def _upsert(
    conn: Connection, table: sa.Table, rows: Sequence[Mapping[str, object]], key: str
) -> None:
    insert = _dialect_insert(conn)
    for chunk in _chunks(rows):
        if insert is None:
            # Portable fallback for other dialects: delete then insert, inside the transaction.
            conn.execute(sa.delete(table).where(table.c[key].in_([r[key] for r in chunk])))
            conn.execute(sa.insert(table), list(chunk))
            continue
        stmt = insert(table)
        stmt = stmt.on_conflict_do_update(
            index_elements=[key],
            set_={c.name: stmt.excluded[c.name] for c in table.columns if c.name != key},
        )
        conn.execute(stmt, list(chunk))


def _insert_ignore(
    conn: Connection, table: sa.Table, rows: Sequence[Mapping[str, object]], keys: Iterable[str]
) -> None:
    insert = _dialect_insert(conn)
    for chunk in _chunks(rows):
        if insert is None:
            conn.execute(sa.insert(table), list(chunk))
            continue
        conn.execute(insert(table).on_conflict_do_nothing(index_elements=list(keys)), list(chunk))
