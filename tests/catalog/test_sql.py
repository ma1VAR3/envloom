"""SQL-specific catalog behavior: URLs, WAL, migrations, bulk loads, observations."""

import importlib.util
import sqlite3
from pathlib import Path

import pytest
import sqlalchemy as sa

from envloom.catalog import SqlCatalog, expand_catalog_url
from envloom.catalog.sql import _insert_ignore, _upsert
from envloom.catalog.tables import VERSION_TABLE, make_tables, units
from envloom.errors import ConfigError, NotFoundError
from envloom.schemas.rollout import RolloutResult
from tests.catalog.test_contract import make_rollout, make_task, make_unit


def test_expand_catalog_url(tmp_path: Path) -> None:
    url = expand_catalog_url("sqlite:///{workspace}/catalog.sqlite", str(tmp_path))
    assert url == f"sqlite:///{tmp_path.resolve()}/catalog.sqlite"
    assert expand_catalog_url("sqlite:///{workspace}/c.db", tmp_path.as_uri()).endswith("/c.db")
    assert expand_catalog_url("postgresql://h/db", "s3://b/x") == "postgresql://h/db"
    with pytest.raises(ConfigError, match="not local"):
        expand_catalog_url("sqlite:///{workspace}/catalog.sqlite", "s3://bucket/ws")


def test_sqlite_file_uses_wal_and_versioned_migrations(tmp_path: Path) -> None:
    cat = SqlCatalog(f"sqlite:///{tmp_path}/deep/dir/catalog.sqlite")
    cat.migrate()
    cat.migrate()
    con = sqlite3.connect(tmp_path / "deep" / "dir" / "catalog.sqlite")
    try:
        assert con.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert con.execute(f"SELECT version_num FROM {VERSION_TABLE}").fetchall() == [("0002",)]
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"repos", "units", "tasks", "rollouts", "observations"} <= tables
    finally:
        con.close()
        cat.close()


def test_bad_urls_raise_config_errors() -> None:
    with pytest.raises(ConfigError, match="invalid catalog URL"):
        SqlCatalog("not a url")
    with pytest.raises(ConfigError, match="no database driver"):
        SqlCatalog("nosuchdialect://x/y")


def test_postgres_url_selects_psycopg_and_hides_password() -> None:
    if importlib.util.find_spec("psycopg") is None:
        with pytest.raises(ConfigError, match=r"envloom\[postgres\]"):
            SqlCatalog("postgresql://user:secret@localhost:1/db")
        return
    cat = SqlCatalog("postgresql://user:secret@localhost:1/db")
    assert cat.engine.dialect.driver == "psycopg"
    assert "secret" not in cat.url


def test_bulk_load_of_many_units(tmp_path: Path) -> None:
    cat = SqlCatalog(f"sqlite:///{tmp_path}/catalog.sqlite")
    cat.migrate()
    batch = [make_unit(i, family="bugfix" if i % 3 else "reconstruct") for i in range(1, 5001)]
    cat.upsert_units(batch)
    cat.upsert_units(batch[:1200])  # re-upsert across chunk boundaries
    assert cat.count_units() == 5000
    assert cat.count_units(family="reconstruct", status="validated") == 1666
    assert cat.count_units(repo_id="r-x-00000000", family="bugfix") == 0
    assert len(cat.list_units(family="reconstruct")) == 1666
    assert len(cat.get_units([u.unit_id for u in batch[::7]])) == len(batch[::7])
    cat.close()


def test_observations_exclude_infra_errors() -> None:
    cat = SqlCatalog("sqlite://")
    cat.migrate()
    broken = RolloutResult.model_validate(
        {
            **make_rollout("bad").model_dump(),
            "infra_error": True,
            "infra_error_kind": "agent_timeout",
        }
    )
    cat.add_rollouts([make_rollout("ok"), broken, make_rollout("ok2", pv="step-1")])
    assert list(cat.iter_observations()) == [
        ("step-0", "t-" + "a" * 16, "u-000000000001", "solved"),
        ("step-0", "t-" + "a" * 16, "u-000000000002", "unsolved"),
        ("step-1", "t-" + "a" * 16, "u-000000000001", "solved"),
        ("step-1", "t-" + "a" * 16, "u-000000000002", "unsolved"),
    ]
    assert len(list(cat.iter_observations(policy_version="step-1"))) == 2
    cat.close()


def test_find_task_prefers_latest_materialization() -> None:
    cat = SqlCatalog("sqlite://")
    cat.migrate()
    v = "vs-" + "1" * 16
    cat.upsert_task(make_task("t-" + "b" * 16, v, minutes=5))
    cat.upsert_task(make_task("t-" + "a" * 16, v, minutes=0))
    found = cat.find_task(v)
    assert found is not None and found.task_id == "t-" + "b" * 16
    cat.close()


def test_generic_dialect_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Other SQL dialects use delete+insert instead of ON CONFLICT (D-26 fallback rule)."""
    cat = SqlCatalog("sqlite://")
    cat.migrate()
    monkeypatch.setattr("envloom.catalog.sql._dialect_insert", lambda conn: None)
    with cat.engine.begin() as conn:
        row = {
            "unit_id": "u-000000000001",
            "repo_id": "r",
            "family": "f",
            "status": "validated",
            "kind": "k",
            "observability": "n/a",
            "record": "{}",
        }
        _upsert(conn, units, [row], "unit_id")
        _upsert(conn, units, [{**row, "status": "rejected"}], "unit_id")
        _insert_ignore(conn, units, [{**row, "unit_id": "u-000000000002"}], ["unit_id"])
        statuses = conn.execute(sa.select(units.c.unit_id, units.c.status)).all()
    assert sorted(statuses) == [("u-000000000001", "rejected"), ("u-000000000002", "validated")]
    cat.close()


@pytest.mark.docker
def test_postgres_bulk_and_concurrency(postgres_url: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cat = SqlCatalog(postgres_url)
    cat.migrate()
    batch = [make_unit(i) for i in range(1, 3001)]
    cat.upsert_units(batch)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda k: cat.add_rollouts([make_rollout(f"r{k}")]), range(20)))
    assert cat.count_units() == 3000
    assert len(cat.list_rollouts()) == 20
    assert len(list(cat.iter_observations())) == 40
    cat.close()


# --- per-workspace scoping (docs/17 §6 E-03) ---


def _fill(cat: SqlCatalog, tag: int) -> None:
    cat.upsert_units([make_unit(tag), make_unit(tag + 1)])
    cat.upsert_task(make_task("t-" + f"{tag:x}" * 16, "vs-" + "a" * 16))
    cat.add_rollouts([make_rollout(f"roll-{tag}")])


def _assert_isolated(cats: dict[int, SqlCatalog]) -> None:
    for tag, cat in cats.items():
        assert [u.unit_id for u in cat.list_units()] == [f"u-{tag:012x}", f"u-{tag + 1:012x}"]
        assert [r.rollout_id for r in cat.list_rollouts()] == [f"roll-{tag}"]
        assert len(list(cat.iter_observations())) == 2
        assert cat.get_task("t-" + f"{tag:x}" * 16).variant_id == "vs-" + "a" * 16
        for other in cats:
            if other != tag:
                with pytest.raises(NotFoundError):
                    cat.get_units([f"u-{other:012x}"])


def test_table_prefixes_share_one_sqlite_file(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path}/shared.sqlite"
    cats = {
        2: SqlCatalog(url),
        4: SqlCatalog(url, table_prefix="ws_a_"),
        6: SqlCatalog(url, table_prefix="ws_b_"),
    }
    try:
        for cat in cats.values():
            cat.migrate()
            cat.migrate()  # idempotent per scope
        for tag, cat in cats.items():
            _fill(cat, tag)
        _assert_isolated(cats)
        con = sqlite3.connect(tmp_path / "shared.sqlite")
        try:
            names = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
            for prefix in ("", "ws_a_", "ws_b_"):
                assert {f"{prefix}units", f"{prefix}{VERSION_TABLE}"} <= names
                assert f"{prefix}ix_units_status" in names
                version = con.execute(f"SELECT version_num FROM {prefix}{VERSION_TABLE}")
                assert version.fetchall() == [("0002",)]
        finally:
            con.close()
    finally:
        for cat in cats.values():
            cat.close()


def test_scope_validation() -> None:
    with pytest.raises(ConfigError, match="no schemas"):
        SqlCatalog("sqlite://", db_schema="ws_a")
    for bad in ("WS_", "1ws", "ws-a", "x" * 25):
        with pytest.raises(ConfigError, match="table prefix"):
            SqlCatalog("sqlite://", table_prefix=bad)
    with pytest.raises(ConfigError, match="schema"):
        make_tables("", "Bad-Schema")
    assert make_tables("ws_a_", "tenant").version_table == "ws_a_" + VERSION_TABLE


def test_password_is_passed_but_never_rendered() -> None:
    if importlib.util.find_spec("psycopg") is None:
        pytest.skip("needs envloom[postgres]")
    cat = SqlCatalog("postgresql://user@localhost:1/db", password="hunter2")
    assert cat.engine.url.password == "hunter2"
    assert "hunter2" not in cat.url and "hunter2" not in repr(cat.engine)


@pytest.mark.docker
def test_postgres_schemas_and_prefixes_share_one_database(postgres_url: str) -> None:
    cats = {
        2: SqlCatalog(postgres_url),
        4: SqlCatalog(postgres_url, db_schema="ws_a"),
        6: SqlCatalog(postgres_url, db_schema="ws_b"),
        8: SqlCatalog(postgres_url, db_schema="ws_a", table_prefix="p_"),
    }
    try:
        for cat in cats.values():
            cat.migrate()
            cat.migrate()
        for tag, cat in cats.items():
            _fill(cat, tag)
        _assert_isolated(cats)
        with cats[2].engine.connect() as conn:
            schemas = set(
                conn.execute(sa.text("SELECT schema_name FROM information_schema.schemata"))
                .scalars()
                .all()
            )
            assert {"ws_a", "ws_b"} <= schemas
            versions = conn.execute(
                sa.text(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    "WHERE table_name LIKE '%envloom_alembic_version'"
                )
            ).all()
        assert sorted(versions) == [
            ("public", VERSION_TABLE),
            ("ws_a", VERSION_TABLE),
            ("ws_a", "p_" + VERSION_TABLE),
            ("ws_b", VERSION_TABLE),
        ]
    finally:
        for cat in cats.values():
            cat.close()
