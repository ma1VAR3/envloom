"""Alembic environment: migrations always run on a connection supplied by ``SqlCatalog``."""

from alembic import context

from envloom.catalog.tables import VERSION_TABLE, metadata

connection = context.config.attributes.get("connection")
if connection is None:  # pragma: no cover - only reachable via the alembic CLI
    raise RuntimeError("run catalog migrations through envloom (`envloom catalog migrate`)")

context.configure(
    connection=connection,
    target_metadata=metadata,
    version_table=VERSION_TABLE,
    render_as_batch=True,  # SQLite cannot ALTER most things; batch mode recreates tables
)
with context.begin_transaction():
    context.run_migrations()
