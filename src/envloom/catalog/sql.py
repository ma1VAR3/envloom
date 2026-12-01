"""SQLAlchemy Core implementation of the :class:`~envloom.catalog.Catalog` (D-26).

SQLite (WAL mode) is the default; PostgreSQL needs ``envloom[postgres]``. Other SQLAlchemy dialects
work through generic fallbacks (no dialect-specific feature without one). Writes use bulk,
chunked statements so pools of 10^5 to 10^6 units load quickly.
"""

import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

import sqlalchemy as sa
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import ArgumentError, NoSuchModuleError
from sqlalchemy.pool import StaticPool

from envloom.catalog import tables as t
from envloom.errors import ConfigError, NotFoundError
from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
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

    Args:
        url: SQLAlchemy URL, e.g. ``sqlite:////abs/ws/catalog.sqlite`` or
            ``postgresql://user@host/db``. Passwords come from the environment (``PGPASSWORD``) or
            the URL; envloom never writes them to files.
        echo: Log every SQL statement (debugging).
    """

    def __init__(self, url: str, *, echo: bool = False) -> None:
        parsed = _normalize_url(url)
        self.url = parsed.render_as_string(hide_password=True)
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
    def engine(self) -> Engine:
        """The SQLAlchemy engine (for catalog-package code and migrations only)."""
        return self._engine

    def close(self) -> None:
        """Release pooled connections."""
        self._engine.dispose()

    # --- schema ---
    def migrate(self) -> None:
        """Run the shipped Alembic migrations up to the newest revision (idempotent)."""
        cfg = AlembicConfig()
        cfg.set_main_option("script_location", str(_MIGRATIONS))
        with self._engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
        _log.debug("catalog %s migrated to head", self.url)

    # --- repos ---
    def upsert_repo(self, profile: RepoProfile) -> None:
        """Insert or replace a repository profile."""
        with self._engine.begin() as conn:
            _upsert(conn, t.repos, [_repo_row(profile)], "repo_id")

    def get_repo(self, repo_id: str) -> RepoProfile:
        """Return a profile."""
        with self._engine.connect() as conn:
            record = conn.execute(
                sa.select(t.repos.c.record).where(t.repos.c.repo_id == repo_id)
            ).scalar_one_or_none()
        if record is None:
            raise NotFoundError(f"unknown repo {repo_id!r}")
        return RepoProfile.model_validate_json(record)

    def list_repos(self, *, status: RepoStatus | None = None) -> list[RepoProfile]:
        """Repositories, optionally filtered by status, sorted by ``repo_id``."""
        query = sa.select(t.repos.c.record).order_by(t.repos.c.repo_id)
        if status is not None:
            query = query.where(t.repos.c.status == status)
        with self._engine.connect() as conn:
            return [RepoProfile.model_validate_json(r) for r in conn.execute(query).scalars()]

    def set_repo_status(
        self, repo_id: str, status: RepoStatus, *, holdout: bool | None = None
    ) -> None:
        """Update a repository's status (and optionally its holdout flag)."""
        with self._engine.begin() as conn:
            record = conn.execute(
                sa.select(t.repos.c.record).where(t.repos.c.repo_id == repo_id).with_for_update()
            ).scalar_one_or_none()
            if record is None:
                raise NotFoundError(f"unknown repo {repo_id!r}")
            update: dict[str, object] = {"status": status}
            if holdout is not None:
                update["holdout"] = holdout
            profile = RepoProfile.model_validate_json(record).model_copy(update=update)
            conn.execute(
                sa.update(t.repos).where(t.repos.c.repo_id == repo_id).values(**_repo_row(profile))
            )

    # --- units ---
    def upsert_units(self, units: Sequence[Unit]) -> None:
        """Insert or replace units (keyed by ``unit_id``) in bulk."""
        rows = list({u.unit_id: _unit_row(u) for u in units}.values())
        if not rows:
            return
        with self._engine.begin() as conn:
            _upsert(conn, t.units, rows, "unit_id")

    def get_units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Return units in the order requested."""
        found: dict[str, str] = {}
        wanted = sorted(set(unit_ids))
        with self._engine.connect() as conn:
            for chunk in _chunks(wanted):
                query = sa.select(t.units.c.unit_id, t.units.c.record).where(
                    t.units.c.unit_id.in_(chunk)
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
        query = sa.select(t.units.c.record).order_by(t.units.c.unit_id)
        if repo_id is not None:
            query = query.where(t.units.c.repo_id == repo_id)
        if family is not None:
            query = query.where(t.units.c.family == family)
        if status is not None:
            query = query.where(t.units.c.status == status)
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
        query = sa.select(sa.func.count()).select_from(t.units)
        if repo_id is not None:
            query = query.where(t.units.c.repo_id == repo_id)
        if family is not None:
            query = query.where(t.units.c.family == family)
        if status is not None:
            query = query.where(t.units.c.status == status)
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
            _upsert(conn, t.tasks, [row], "task_id")

    def get_task(self, task_id: str) -> Task:
        """Return a task record."""
        with self._engine.connect() as conn:
            record = conn.execute(
                sa.select(t.tasks.c.record).where(t.tasks.c.task_id == task_id)
            ).scalar_one_or_none()
        if record is None:
            raise NotFoundError(f"unknown task {task_id!r}")
        return Task.model_validate_json(record)

    def find_task(self, variant_id: str) -> Task | None:
        """The most recently materialized task of a variant, if any."""
        query = (
            sa.select(t.tasks.c.record)
            .where(t.tasks.c.variant_id == variant_id)
            .order_by(t.tasks.c.materialized_at.desc(), t.tasks.c.task_id)
            .limit(1)
        )
        with self._engine.connect() as conn:
            record = conn.execute(query).scalar_one_or_none()
        return None if record is None else Task.model_validate_json(record)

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
                        sa.select(t.rollouts.c.rollout_id).where(t.rollouts.c.rollout_id.in_(chunk))
                    ).scalars()
                )
            new = [r for rid, r in unique.items() if rid not in existing]
            if not new:
                return
            _insert_ignore(
                conn,
                t.rollouts,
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
                _insert_ignore(conn, t.observations, list(obs.values()), ["rollout_id", "unit_id"])

    def list_rollouts(
        self, *, task_id: str | None = None, policy_version: str | None = None
    ) -> list[RolloutResult]:
        """Rollouts matching all given filters, in insertion order."""
        query = sa.select(t.rollouts.c.record).order_by(t.rollouts.c.seq)
        if task_id is not None:
            query = query.where(t.rollouts.c.task_id == task_id)
        if policy_version is not None:
            query = query.where(t.rollouts.c.policy_version == policy_version)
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
                t.observations.c.policy_version,
                t.observations.c.task_id,
                t.observations.c.unit_id,
                t.observations.c.outcome,
            )
            .join(t.rollouts, t.rollouts.c.rollout_id == t.observations.c.rollout_id)
            .where(t.observations.c.infra_error.is_(False))
            .order_by(t.rollouts.c.seq, t.observations.c.unit_id)
        )
        if policy_version is not None:
            query = query.where(t.observations.c.policy_version == policy_version)
        with self._engine.connect() as conn:
            for pv, tid, uid, outcome in conn.execute(query):
                yield str(pv), str(tid), str(uid), str(outcome)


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
