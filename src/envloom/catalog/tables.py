"""SQLAlchemy Core table definitions of the catalog (``docs/02`` §5, D-26).

Each row stores the full pydantic record as JSON text (``record``) plus indexed columns for the
filters the :class:`~envloom.catalog.Catalog` protocol offers. JSON text, not a native JSON type,
keeps the schema portable across SQL dialects. Changes to these tables need a new Alembic migration
in ``envloom/catalog/migrations/versions``.
"""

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

__all__ = ["VERSION_TABLE", "metadata", "observations", "repos", "rollouts", "tasks", "units"]

#: Alembic's bookkeeping table; prefixed so catalogs can share a database with other applications.
VERSION_TABLE = "envloom_alembic_version"

metadata = MetaData()

repos = Table(
    "repos",
    metadata,
    Column("repo_id", String(128), primary_key=True),
    Column("name", String(256), nullable=False),
    Column("status", String(16), nullable=False),
    Column("holdout", Boolean, nullable=False),
    Column("visibility", String(16), nullable=False),
    Column("record", Text, nullable=False),
    Index("ix_repos_status", "status"),
)

units = Table(
    "units",
    metadata,
    Column("unit_id", String(32), primary_key=True),
    Column("repo_id", String(128), nullable=False),
    Column("family", String(64), nullable=False),
    Column("status", String(16), nullable=False),
    Column("kind", String(64), nullable=False),
    Column("observability", String(16), nullable=False),
    Column("record", Text, nullable=False),
    Index("ix_units_repo_family_status", "repo_id", "family", "status"),
    Index("ix_units_family_status", "family", "status"),
    Index("ix_units_status", "status"),
)

tasks = Table(
    "tasks",
    metadata,
    Column("task_id", String(32), primary_key=True),
    Column("variant_id", String(32), nullable=False),
    Column("status", String(16), nullable=False),
    Column("materialized_at", DateTime(timezone=True), nullable=False),
    Column("record", Text, nullable=False),
    Index("ix_tasks_variant_id", "variant_id"),
)

rollouts = Table(
    "rollouts",
    metadata,
    # Insertion order for list_rollouts; SQLite only autoincrements INTEGER PRIMARY KEY.
    Column(
        "seq", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("rollout_id", String(256), nullable=False, unique=True),
    Column("task_id", String(32), nullable=False),
    Column("policy_version", String(256), nullable=False),
    Column("record", Text, nullable=False),
    Index("ix_rollouts_task_id", "task_id"),
    Index("ix_rollouts_policy_version", "policy_version"),
)

#: Denormalized per-unit outcomes for fast difficulty-model fitting (``docs/02`` §5).
observations = Table(
    "observations",
    metadata,
    Column("rollout_id", String(256), primary_key=True),
    Column("unit_id", String(32), primary_key=True),
    Column("task_id", String(32), nullable=False),
    Column("policy_version", String(256), nullable=False),
    Column("outcome", String(16), nullable=False),
    Column("infra_error", Boolean, nullable=False),
    Column("is_eval_only", Boolean, nullable=False),
    Index("ix_observations_unit_id", "unit_id"),
    Index("ix_observations_policy_version", "policy_version"),
)
