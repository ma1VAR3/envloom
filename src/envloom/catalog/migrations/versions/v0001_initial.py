"""Initial catalog schema: repos, units, tasks, rollouts, observations.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Create the v0.1 tables."""
    op.create_table(
        "repos",
        sa.Column("repo_id", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("holdout", sa.Boolean, nullable=False),
        sa.Column("visibility", sa.String(16), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
    )
    op.create_index("ix_repos_status", "repos", ["status"])
    op.create_table(
        "units",
        sa.Column("unit_id", sa.String(32), primary_key=True),
        sa.Column("repo_id", sa.String(128), nullable=False),
        sa.Column("family", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("observability", sa.String(16), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
    )
    op.create_index("ix_units_repo_family_status", "units", ["repo_id", "family", "status"])
    op.create_index("ix_units_family_status", "units", ["family", "status"])
    op.create_index("ix_units_status", "units", ["status"])
    op.create_table(
        "tasks",
        sa.Column("task_id", sa.String(32), primary_key=True),
        sa.Column("variant_id", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("materialized_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("record", sa.Text, nullable=False),
    )
    op.create_index("ix_tasks_variant_id", "tasks", ["variant_id"])
    op.create_table(
        "rollouts",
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
    )
    op.create_index("ix_rollouts_task_id", "rollouts", ["task_id"])
    op.create_index("ix_rollouts_policy_version", "rollouts", ["policy_version"])
    op.create_table(
        "observations",
        sa.Column("rollout_id", sa.String(256), primary_key=True),
        sa.Column("unit_id", sa.String(32), primary_key=True),
        sa.Column("task_id", sa.String(32), nullable=False),
        sa.Column("policy_version", sa.String(256), nullable=False),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("infra_error", sa.Boolean, nullable=False),
        sa.Column("is_eval_only", sa.Boolean, nullable=False),
    )
    op.create_index("ix_observations_unit_id", "observations", ["unit_id"])
    op.create_index("ix_observations_policy_version", "observations", ["policy_version"])


def downgrade() -> None:
    """Drop every table (destroys the index; storage remains the source of truth)."""
    for table in ("observations", "rollouts", "tasks", "units", "repos"):
        op.drop_table(table)
