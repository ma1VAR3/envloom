"""SQLAlchemy Core table definitions of the catalog (``docs/02`` §5, D-26).

Each row stores the full pydantic record as JSON text (``record``) plus indexed columns for the
filters the :class:`~envloom.catalog.Catalog` protocol offers. JSON text, not a native JSON type,
keeps the schema portable across SQL dialects. Changes to these tables need a new Alembic migration
in ``envloom/catalog/migrations/versions``.

Tables are built per catalog by :func:`make_tables`, so several workspaces can share one database
under different **table prefixes** and/or **schemas** (``docs/17`` §6 E-03). The module-level
tables are the unscoped default (prefix ``""``, no schema) and are read-only.
"""

import re
from dataclasses import dataclass

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
)

from envloom.errors import ConfigError

__all__ = [
    "MAX_TABLE_PREFIX_LEN",
    "SCHEMA_PATTERN",
    "TABLE_PREFIX_PATTERN",
    "VERSION_TABLE",
    "CatalogTables",
    "check_scope",
    "make_tables",
    "metadata",
    "observations",
    "repos",
    "rollouts",
    "sessions",
    "tasks",
    "units",
]

#: Alembic's bookkeeping table; prefixed so catalogs can share a database with other applications.
VERSION_TABLE = "envloom_alembic_version"

#: Longest table prefix: keeps every prefixed table and index name within PostgreSQL's
#: 63-character identifier limit.
MAX_TABLE_PREFIX_LEN = 24
#: A table prefix: empty, or a lower-case identifier starting with a letter.
TABLE_PREFIX_PATTERN = rf"^([a-z][a-z0-9_]{{0,{MAX_TABLE_PREFIX_LEN - 1}}})?$"
#: A database schema name: a lower-case SQL identifier of at most 63 characters.
SCHEMA_PATTERN = r"^[a-z_][a-z0-9_]{0,62}$"


@dataclass(frozen=True, slots=True)
class CatalogTables:
    """The catalog tables of one scope (table prefix plus optional schema)."""

    prefix: str
    schema: str | None
    metadata: MetaData
    repos: Table
    units: Table
    tasks: Table
    rollouts: Table
    observations: Table
    sessions: Table

    @property
    def version_table(self) -> str:
        """Name of this scope's Alembic version table."""
        return f"{self.prefix}{VERSION_TABLE}"


def check_scope(prefix: str, schema: str | None) -> None:
    """Validate a table prefix and a schema name.

    Raises:
        ConfigError: If either is not a lower-case SQL identifier of acceptable length.
    """
    if not re.fullmatch(TABLE_PREFIX_PATTERN, prefix):
        raise ConfigError(
            f"invalid catalog table prefix {prefix!r}: use lower-case letters, digits and '_', "
            f"starting with a letter, at most {MAX_TABLE_PREFIX_LEN} characters"
        )
    if schema is not None and not re.fullmatch(SCHEMA_PATTERN, schema):
        raise ConfigError(
            f"invalid catalog schema {schema!r}: use a lower-case SQL identifier "
            "(letters, digits and '_', at most 63 characters)"
        )


def make_tables(prefix: str = "", schema: str | None = None) -> CatalogTables:
    """Build the catalog tables, named ``<prefix><table>``, in ``schema`` (``None``: default).

    Index names carry the prefix too: SQLite and PostgreSQL scope index names to the database or
    schema, not to the table.

    Raises:
        ConfigError: If the prefix or schema is invalid (see :func:`check_scope`).
    """
    check_scope(prefix, schema)
    p = prefix
    md = MetaData(schema=schema)
    repos_t = Table(
        f"{p}repos",
        md,
        Column("repo_id", String(128), primary_key=True),
        Column("name", String(256), nullable=False),
        Column("status", String(16), nullable=False),
        Column("holdout", Boolean, nullable=False),
        Column("visibility", String(16), nullable=False),
        Column("record", Text, nullable=False),
        Index(f"{p}ix_repos_status", "status"),
    )
    units_t = Table(
        f"{p}units",
        md,
        Column("unit_id", String(32), primary_key=True),
        Column("repo_id", String(128), nullable=False),
        Column("family", String(64), nullable=False),
        Column("status", String(16), nullable=False),
        Column("kind", String(64), nullable=False),
        Column("observability", String(16), nullable=False),
        Column("record", Text, nullable=False),
        Index(f"{p}ix_units_repo_family_status", "repo_id", "family", "status"),
        Index(f"{p}ix_units_family_status", "family", "status"),
        Index(f"{p}ix_units_status", "status"),
    )
    tasks_t = Table(
        f"{p}tasks",
        md,
        Column("task_id", String(32), primary_key=True),
        Column("variant_id", String(32), nullable=False),
        Column("status", String(16), nullable=False),
        Column("materialized_at", DateTime(timezone=True), nullable=False),
        Column("record", Text, nullable=False),
        Index(f"{p}ix_tasks_variant_id", "variant_id"),
    )
    rollouts_t = Table(
        f"{p}rollouts",
        md,
        # Insertion order for list_rollouts; SQLite only autoincrements INTEGER PRIMARY KEY.
        Column(
            "seq",
            BigInteger().with_variant(Integer, "sqlite"),
            primary_key=True,
            autoincrement=True,
        ),
        Column("rollout_id", String(256), nullable=False, unique=True),
        Column("task_id", String(32), nullable=False),
        Column("policy_version", String(256), nullable=False),
        Column("record", Text, nullable=False),
        Index(f"{p}ix_rollouts_task_id", "task_id"),
        Index(f"{p}ix_rollouts_policy_version", "policy_version"),
    )
    # Denormalized per-unit outcomes for fast difficulty-model fitting (docs/02 §5).
    observations_t = Table(
        f"{p}observations",
        md,
        Column("rollout_id", String(256), primary_key=True),
        Column("unit_id", String(32), primary_key=True),
        Column("task_id", String(32), nullable=False),
        Column("policy_version", String(256), nullable=False),
        Column("outcome", String(16), nullable=False),
        Column("infra_error", Boolean, nullable=False),
        Column("is_eval_only", Boolean, nullable=False),
        Index(f"{p}ix_observations_unit_id", "unit_id"),
        Index(f"{p}ix_observations_policy_version", "policy_version"),
    )
    # Online sessions and their single-writer lease (docs/17 §6 E-05, E-06; migration 0002).
    sessions_t = Table(
        f"{p}sessions",
        md,
        Column("session_id", String(32), primary_key=True),
        Column("name", String(200), nullable=False, unique=True),
        Column("status", String(16), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("lease_holder", String(256), nullable=True),
        Column("lease_expires_at", DateTime(timezone=True), nullable=True),
        Column("heartbeat_at", DateTime(timezone=True), nullable=True),
        Column("record", Text, nullable=False),
    )
    return CatalogTables(
        prefix=prefix,
        schema=schema,
        metadata=md,
        repos=repos_t,
        units=units_t,
        tasks=tasks_t,
        rollouts=rollouts_t,
        observations=observations_t,
        sessions=sessions_t,
    )


_DEFAULT = make_tables()
metadata = _DEFAULT.metadata
repos = _DEFAULT.repos
units = _DEFAULT.units
tasks = _DEFAULT.tasks
rollouts = _DEFAULT.rollouts
observations = _DEFAULT.observations
sessions = _DEFAULT.sessions
