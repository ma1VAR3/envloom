"""Alembic environment: migrations always run on a connection supplied by ``SqlCatalog``.

``SqlCatalog`` also passes its :class:`~envloom.catalog.tables.CatalogTables`, so the version table
and every revision use the catalog's table prefix and schema (``docs/17`` §6 E-03).
"""

from alembic import context

from envloom.catalog.tables import CatalogTables

connection = context.config.attributes.get("connection")
tables = context.config.attributes.get("tables")
if connection is None or not isinstance(tables, CatalogTables):  # pragma: no cover - CLI only
    raise RuntimeError("run catalog migrations through envloom (`envloom catalog migrate`)")

context.configure(
    connection=connection,
    target_metadata=tables.metadata,
    version_table=tables.version_table,
    version_table_schema=tables.schema,
    render_as_batch=True,  # SQLite cannot ALTER most things; batch mode recreates tables
    envloom_tables=tables,  # read by migration_scope() (SCOPE_OPTION)
)
with context.begin_transaction():
    context.run_migrations()
