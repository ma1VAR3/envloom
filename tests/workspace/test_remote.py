"""A workspace on an S3-compatible store with a PostgreSQL catalog, built from config only."""

import uuid
from pathlib import Path

import pytest

from envloom.catalog import SqlCatalog
from envloom.storage import FsspecStorage
from envloom.workspace import Workspace, WorkspaceCredentials, repo_key
from tests.catalog.conftest import PG_PASSWORD, postgres_port, postgres_url  # noqa: F401
from tests.fakes import FIXTURES, MINILIB_REPO_ID, minilib_profile
from tests.storage.conftest import S3_BUCKET, s3_endpoint  # noqa: F401 - fixtures


@pytest.mark.docker
def test_s3_and_postgres_workspace(
    tmp_path: Path,
    s3_endpoint: str,  # noqa: F811
    postgres_url: str,  # noqa: F811
) -> None:
    location = f"s3://{S3_BUCKET}/ws-{uuid.uuid4().hex[:8]}"
    # Configuration is stored in envloom.yaml, so the password goes through credentials.
    catalog_url = postgres_url.replace(f":{PG_PASSWORD}@", "@")
    credentials = WorkspaceCredentials(catalog_options={"password": PG_PASSWORD})
    config = {
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
        "backends": {
            "storage": {"kind": "s3", "options": {"endpoint_url": s3_endpoint}},
            "catalog": {"url": catalog_url},
            "sandbox": {"kind": "unsafe_local"},
        },
    }
    with Workspace.init(location, config=config, credentials=credentials) as ws:
        assert PG_PASSWORD.encode() not in ws.storage.read_bytes("envloom.yaml")
        assert isinstance(ws.storage, FsspecStorage) and isinstance(ws.catalog, SqlCatalog)
        ws.catalog.upsert_repo(minilib_profile(status="onboarded"))
        ws.storage.upload_dir(FIXTURES / "repos" / "minilib", repo_key(MINILIB_REPO_ID, "fork"))
        ws.accept([MINILIB_REPO_ID])
        with ws.context("bugfix") as ctx:
            fork = ctx.repo_dir(MINILIB_REPO_ID)
            assert any(fork.rglob("*.py"))
    overrides = {
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
        "backends": {"storage": {"kind": "s3", "options": {"endpoint_url": s3_endpoint}}},
    }
    with Workspace.open(location, overrides=overrides, credentials=credentials) as again:
        assert again.catalog.get_repo(MINILIB_REPO_ID).status == "accepted"
