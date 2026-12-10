"""Catalog fixtures: the contract suite runs on every implementation (and the shared fake)."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from envloom.catalog import Catalog, SqlCatalog
from tests.dockerutil import service_container
from tests.fakes import MemoryCatalog

PG_IMAGE = "postgres:16-alpine"
PG_PASSWORD = "envloom-test"  # throwaway password of a local test container


def _pg_ready(port: int) -> bool:
    import psycopg

    try:
        with psycopg.connect(
            f"postgresql://postgres:{PG_PASSWORD}@127.0.0.1:{port}/postgres", connect_timeout=2
        ):
            return True
    except psycopg.OperationalError:
        return False


@pytest.fixture(scope="session")
def postgres_port() -> Iterator[int]:
    """A PostgreSQL server in Docker."""
    with service_container(
        PG_IMAGE, 5432, env={"POSTGRES_PASSWORD": PG_PASSWORD}, ready=_pg_ready
    ) as port:
        yield port


@pytest.fixture
def postgres_url(postgres_port: int) -> str:
    """URL of a fresh, empty database on the test server."""
    import psycopg

    name = f"t_{uuid.uuid4().hex[:12]}"
    base = f"postgresql://postgres:{PG_PASSWORD}@127.0.0.1:{postgres_port}"
    with psycopg.connect(f"{base}/postgres", autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    return f"{base}/{name}"


@pytest.fixture(
    params=[
        "sqlite-file",
        "sqlite-memory",
        "fake",
        pytest.param("postgres", marks=pytest.mark.docker),
    ]
)
def catalog(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Catalog]:
    kind = request.param
    cat: Catalog
    if kind == "sqlite-file":
        cat = SqlCatalog(f"sqlite:///{tmp_path}/ws/catalog.sqlite")
    elif kind == "sqlite-memory":
        cat = SqlCatalog("sqlite://")
    elif kind == "fake":
        cat = MemoryCatalog()
    else:
        cat = SqlCatalog(request.getfixturevalue("postgres_url"))
    cat.migrate()
    yield cat
    if isinstance(cat, SqlCatalog):
        cat.close()
