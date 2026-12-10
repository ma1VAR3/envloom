"""Alembic migrations of the catalog schema, run by :meth:`SqlCatalog.migrate`.

Revisions are scope-aware: they create ``<prefix><table>`` in the catalog's schema, read from the
migration context through :func:`migration_scope` (``docs/17`` §6 E-03).
"""

__all__ = ["SCOPE_OPTION", "migration_scope"]

#: Key of the :class:`~envloom.catalog.tables.CatalogTables` in the Alembic context options.
SCOPE_OPTION = "envloom_tables"


def migration_scope() -> tuple[str, str | None]:
    """``(table_prefix, schema)`` of the catalog being migrated (call inside a revision)."""
    from alembic import op

    from envloom.catalog.tables import CatalogTables

    tables = op.get_context().opts.get(SCOPE_OPTION)
    if not isinstance(tables, CatalogTables):  # pragma: no cover - env.py always sets it
        raise RuntimeError("catalog migrations must run through SqlCatalog.migrate()")
    return tables.prefix, tables.schema
