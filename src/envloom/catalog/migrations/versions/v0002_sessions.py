"""Online sessions and their single-writer lease (``docs/17`` §6 E-05, E-06).

One row per session: identity (``record``, the :class:`~envloom.schemas.session.SessionRecord`),
a unique ``name`` (same name resumes), and the lease columns. Scope-aware like ``0001``.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

from envloom.catalog.migrations import migration_scope

revision = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    """Create the ``sessions`` table."""
    p, schema = migration_scope()
    op.create_table(
        f"{p}sessions",
        sa.Column("session_id", sa.String(32), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False, unique=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease_holder", sa.String(256), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("record", sa.Text, nullable=False),
        schema=schema,
    )


def downgrade() -> None:
    """Drop the ``sessions`` table."""
    p, schema = migration_scope()
    op.drop_table(f"{p}sessions", schema=schema)
