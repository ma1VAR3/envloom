"""Initial catalog schema: repos, units, tasks, rollouts, observations.

Tables and indexes are named ``<prefix><name>`` in the catalog's schema
(:func:`envloom.catalog.migrations.migration_scope`); the default scope (no prefix, no schema)
creates exactly the original names.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

from envloom.catalog.migrations import migration_scope

revision = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None

_TABLES = ("observations", "rollouts", "tasks", "units", "repos")


def upgrade() -> None:
    """Create the v0.1 tables."""
    p, schema = migration_scope()
    op.create_table(
        f"{p}repos",
        sa.Column("repo_id", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("holdout", sa.Boolean, nullable=False),
        sa.Column("visibility", sa.String(16), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
        schema=schema,
    )
    op.create_index(f"{p}ix_repos_status", f"{p}repos", ["status"], schema=schema)
    op.create_table(
        f"{p}units",
        sa.Column("unit_id", sa.String(32), primary_key=True),
        sa.Column("repo_id", sa.String(128), nullable=False),
        sa.Column("family", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("observability", sa.String(16), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
        schema=schema,
    )
    op.create_index(
        f"{p}ix_units_repo_family_status",
        f"{p}units",
        ["repo_id", "family", "status"],
        schema=schema,
    )
    op.create_index(f"{p}ix_units_family_status", f"{p}units", ["family", "status"], schema=schema)
    op.create_index(f"{p}ix_units_status", f"{p}units", ["status"], schema=schema)
    op.create_table(
        f"{p}tasks",
        sa.Column("task_id", sa.String(32), primary_key=True),
        sa.Column("variant_id", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("materialized_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
        schema=schema,
    )
    op.create_index(f"{p}ix_tasks_variant_id", f"{p}tasks", ["variant_id"], schema=schema)
    op.create_table(
        f"{p}rollouts",
        sa.Column(
            "seq",
            sa.BigInteger().with_variant(sa.Integer, "sqlite"),
            primary_key=True,
            autoincrement=True,
        ),
        sa.Column("rollout_id", sa.String(256), nullable=False, unique=True),
        sa.Column("task_id", sa.String(32), nullable=False),
        sa.Column("policy_version", sa.String(256), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
        schema=schema,
    )
    op.create_index(f"{p}ix_rollouts_task_id", f"{p}rollouts", ["task_id"], schema=schema)
    op.create_index(
        f"{p}ix_rollouts_policy_version", f"{p}rollouts", ["policy_version"], schema=schema
    )
    op.create_table(
        f"{p}observations",
        sa.Column("rollout_id", sa.String(256), primary_key=True),
        sa.Column("unit_id", sa.String(32), primary_key=True),
        sa.Column("task_id", sa.String(32), nullable=False),
        sa.Column("policy_version", sa.String(256), nullable=False),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("infra_error", sa.Boolean, nullable=False),
        sa.Column("is_eval_only", sa.Boolean, nullable=False),
        schema=schema,
    )
    op.create_index(f"{p}ix_observations_unit_id", f"{p}observations", ["unit_id"], schema=schema)
    op.create_index(
        f"{p}ix_observations_policy_version",
        f"{p}observations",
        ["policy_version"],
        schema=schema,
    )


def downgrade() -> None:
    """Drop every table (destroys the index; storage remains the source of truth)."""
    p, schema = migration_scope()
    for table in _TABLES:
        op.drop_table(f"{p}{table}", schema=schema)
