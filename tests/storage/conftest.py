"""Storage fixtures: one contract suite over every implementation."""

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from envloom.storage import FsspecStorage, LocalStorage, Storage, WorkingSetCache
from tests.dockerutil import service_container
from tests.storage.no_rename_fs import NoRenameFileSystem

S3_IMAGE = "chrislusf/seaweedfs:latest"
"""S3-compatible server for the docker test. MinIO images are no longer pullable anonymously
(2026-11-30), so the suite uses SeaweedFS's S3 gateway, which accepts any credentials."""
S3_BUCKET = "envloom-test"


@pytest.fixture
def cache(tmp_path: Path) -> WorkingSetCache:
    return WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024**2)


def _s3_ready(port: int) -> bool:
    import s3fs

    try:
        s3fs.S3FileSystem(endpoint_url=f"http://127.0.0.1:{port}").mkdir(S3_BUCKET)
    except (OSError, ValueError):
        return False
    return True


@pytest.fixture(scope="session")
def s3_endpoint() -> Iterator[str]:
    """An S3-compatible server in Docker; credentials in the standard AWS environment variables."""
    saved = {k: os.environ.get(k) for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")}
    os.environ["AWS_ACCESS_KEY_ID"] = "envloom-test"  # throwaway values for a local container
    os.environ["AWS_SECRET_ACCESS_KEY"] = "envloom-test"
    try:
        with service_container(
            S3_IMAGE, 8333, command=["server", "-s3", "-dir=/data"], ready=_s3_ready
        ) as port:
            yield f"http://127.0.0.1:{port}"
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture(
    params=[
        "local",
        "fsspec-file",
        "fsspec-memory",
        "fsspec-norename",
        pytest.param("s3", marks=pytest.mark.docker),
    ]
)
def storage(
    request: pytest.FixtureRequest, tmp_path: Path, cache: WorkingSetCache
) -> Iterator[Storage]:
    kind = request.param
    if kind == "local":
        yield LocalStorage(tmp_path / "ws", local_cache=cache)
    elif kind == "fsspec-file":
        yield FsspecStorage((tmp_path / "ws").as_uri(), local_cache=cache)
    elif kind == "fsspec-memory":
        yield FsspecStorage(f"memory://envloom-{uuid.uuid4().hex}", local_cache=cache)
    elif kind == "fsspec-norename":
        # An object store without rename (E-22): the whole contract must hold without one.
        fs = NoRenameFileSystem()
        before = len(fs.attempts)
        yield FsspecStorage(f"norename://ws-{uuid.uuid4().hex}", fs=fs, local_cache=cache)
        assert fs.attempts[before:] == []
    else:
        endpoint = request.getfixturevalue("s3_endpoint")
        yield FsspecStorage(
            f"s3://{S3_BUCKET}/ws-{uuid.uuid4().hex[:8]}",
            local_cache=cache,
            endpoint_url=endpoint,
        )
