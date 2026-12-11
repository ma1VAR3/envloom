"""Per-workspace scoping (``docs/17`` §6 E-03, E-04) and stores without rename (E-22).

Two workspaces run in one process on the *same* backing store and the *same* database: storage
is scoped by the workspace location (a key prefix on object stores) and the catalog by a table
prefix or schema. Credentials are passed per workspace and never written to ``envloom.yaml``.
"""

import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from envloom.events import JsonlSink
from envloom.events.bus import new_event
from envloom.schemas.events import NoteEvent, NotePayload
from envloom.storage import FsspecStorage, WorkingSetCache
from envloom.workspace import CONFIG_KEY, Workspace, WorkspaceCredentials, repo_key
from tests.catalog.conftest import PG_PASSWORD, postgres_port, postgres_url  # noqa: F401
from tests.catalog.test_contract import make_unit
from tests.fakes import FIXTURES, MINILIB_REPO_ID, minilib_profile
from tests.storage.conftest import S3_BUCKET, s3_endpoint  # noqa: F401 - fixture
from tests.storage.no_rename_fs import NoRenameFileSystem

#: Workspace-global difficulty prior (docs/06 §5); written by envloom.difficulty via Storage.
PRIOR_KEY = "difficulty/global_prior.json"
SECRET = "do-not-persist-3f9a"


@dataclass
class Side:
    """How to reach one workspace of the pair."""

    location: str
    config: dict[str, Any]
    reopen: dict[str, Any]
    credentials: WorkspaceCredentials | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _pair(kind: str, tmp_path: Path, request: pytest.FixtureRequest) -> tuple[Side, Side]:
    run = uuid.uuid4().hex[:10]
    resources = {"local_cache_dir": str(tmp_path / "cache")}
    creds: list[WorkspaceCredentials | None]
    if kind == "remote":
        endpoint = request.getfixturevalue("s3_endpoint")
        url = request.getfixturevalue("postgres_url")
        catalog_url = url.replace(f":{PG_PASSWORD}@", "@")  # the password goes via credentials
        storage = {"kind": "s3", "options": {"endpoint_url": endpoint}}
        root = f"s3://{S3_BUCKET}/run-{run}"
        scopes: tuple[dict[str, str], dict[str, str]] = (
            {"db_schema": "ws_a"},
            {"table_prefix": "ws_b_"},
        )
        creds = [
            WorkspaceCredentials(
                storage_options={"key": "envloom-test", "secret": "envloom-test"},
                catalog_options={"password": PG_PASSWORD},
            )
            for _ in range(2)
        ]
    else:
        catalog_url = f"sqlite:///{tmp_path}/shared.sqlite"
        scopes = ({"table_prefix": "ws_a_"}, {"table_prefix": "ws_b_"})
        if kind == "local":
            storage, root = {"kind": "local"}, str(tmp_path / "store")
            creds = [None, None]
        else:  # one in-memory "bucket"; memory filesystems accept (and ignore) credentials
            storage, root = {"kind": "memory"}, f"memory://bucket-{run}"
            creds = [
                WorkspaceCredentials(storage_options={"key": f"key-{s}", "secret": SECRET})
                for s in ("a", "b")
            ]
    sides = []
    for name, scope, cred in zip(("a", "b"), scopes, creds, strict=True):
        backends = {"storage": storage, "catalog": {"url": catalog_url, **scope}, "sinks": []}
        sides.append(
            Side(
                location=f"{root}/ws-{name}",
                config={"seed": 1, "resources": resources, "backends": backends},
                reopen={"resources": resources, "backends": {"storage": storage}},
                credentials=cred,
            )
        )
    return sides[0], sides[1]


def _exercise(ws: Workspace, tag: str) -> None:
    """The same IDs and keys in both workspaces, with different contents."""
    status = "onboarded" if tag == "a" else "rejected"
    ws.catalog.upsert_repo(minilib_profile(status=status))
    ws.catalog.upsert_units([make_unit(1 if tag == "a" else 2)])
    ws.storage.upload_dir(FIXTURES / "repos" / "minilib", repo_key(MINILIB_REPO_ID, "fork"))
    ws.storage.write_bytes(repo_key(MINILIB_REPO_ID, "owner.txt"), tag.encode())
    with ws.context("bugfix") as ctx:
        fork = ctx.repo_dir(MINILIB_REPO_ID)
        assert any(fork.rglob("*.py"))


def _check(ws: Workspace, tag: str) -> None:
    status = "onboarded" if tag == "a" else "rejected"
    assert [r.status for r in ws.catalog.list_repos()] == [status]
    assert [u.unit_id for u in ws.catalog.list_units()] == [
        make_unit(1 if tag == "a" else 2).unit_id
    ]
    assert ws.storage.read_bytes(repo_key(MINILIB_REPO_ID, "owner.txt")) == tag.encode()
    stored = ws.storage.read_bytes(CONFIG_KEY)
    assert SECRET.encode() not in stored and PG_PASSWORD.encode() not in stored


@pytest.fixture(params=["local", "memory", pytest.param("remote", marks=pytest.mark.docker)])
def pair(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[Side, Side, Workspace, Workspace]]:
    a, b = _pair(request.param, tmp_path, request)
    ws_a = Workspace.init(a.location, config=a.config, credentials=a.credentials)
    ws_b = Workspace.init(b.location, config=b.config, credentials=b.credentials)
    try:
        yield a, b, ws_a, ws_b
    finally:
        ws_a.close()
        ws_b.close()


def test_two_workspaces_share_store_and_database(
    pair: tuple[Side, Side, Workspace, Workspace],
) -> None:
    a, b, ws_a, ws_b = pair
    with ThreadPoolExecutor(2) as pool:  # concurrently, as an embedding service would
        list(pool.map(_exercise, (ws_a, ws_b), ("a", "b")))
    _check(ws_a, "a")
    _check(ws_b, "b")
    ws_a.close()
    ws_b.close()
    for side, tag in ((a, "a"), (b, "b")):
        with Workspace.open(
            side.location, overrides=side.reopen, credentials=side.credentials
        ) as again:
            _check(again, tag)


def test_credentials_are_per_workspace_and_never_persisted(
    pair: tuple[Side, Side, Workspace, Workspace],
) -> None:
    a, b, ws_a, ws_b = pair
    if a.credentials is None or b.credentials is None:
        pytest.skip("local storage takes no credentials")
    assert SECRET not in repr(a.credentials) and "storage_options" in repr(a.credentials)
    fs_a = ws_a.storage._fs  # type: ignore[attr-defined]
    fs_b = ws_b.storage._fs  # type: ignore[attr-defined]
    assert fs_a is not fs_b  # no filesystem instance (client, listing cache) is shared
    assert fs_a.storage_options["key"] == a.credentials.storage_options["key"]
    assert fs_b.storage_options["key"] == b.credentials.storage_options["key"]


def test_difficulty_prior_never_crosses_workspaces(
    pair: tuple[Side, Side, Workspace, Workspace],
) -> None:
    """E-04: the workspace-global prior lives in workspace-scoped storage."""
    _, _, ws_a, ws_b = pair
    ws_a.storage.write_bytes(PRIOR_KEY, b'{"schema_version": 1, "owner": "a"}')
    assert not ws_b.storage.exists(PRIOR_KEY)
    assert list(ws_b.storage.list_keys("difficulty/")) == []
    ws_b.storage.write_bytes(PRIOR_KEY, b'{"schema_version": 1, "owner": "b"}')
    assert b'"a"' in ws_a.storage.read_bytes(PRIOR_KEY)
    assert b'"b"' in ws_b.storage.read_bytes(PRIOR_KEY)


def test_workspace_on_a_store_without_rename(tmp_path: Path) -> None:
    """E-22: workspace writes commit with whole-object puts; nothing renames, moves or copies."""
    fs = NoRenameFileSystem()
    before = len(fs.attempts)
    location = f"norename://ws-{uuid.uuid4().hex}"
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10**8)
    config = {
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
        "backends": {"catalog": {"url": f"sqlite:///{tmp_path}/catalog.sqlite"}, "sinks": []},
    }
    with Workspace.init(
        location, config=config, storage=FsspecStorage(location, fs=fs, local_cache=cache)
    ) as ws:
        _exercise(ws, "a")
        ws.storage.write_bytes(PRIOR_KEY, b"{}")
        ws.storage.write_bytes(PRIOR_KEY, b'{"v": 2}')  # replace in place
        ws.storage.put_blob(b"blob")
        ws.storage.put_blob(b"blob")
        sink = JsonlSink(storage=ws.storage, key="sessions/s-x/events.jsonl", upload_every=2)
        for i in range(5):
            sink.emit(new_event(NoteEvent, NotePayload(text=f"n{i}")))
        sink.close()
        lines = ws.storage.read_bytes("sessions/s-x/events.jsonl").splitlines()
        assert len(lines) == 5
    reopened = FsspecStorage(location, fs=fs, local_cache=cache)
    with Workspace.open(location, overrides=config, storage=reopened) as again:
        _check(again, "a")
        assert again.storage.read_bytes(PRIOR_KEY) == b'{"v": 2}'
    assert fs.attempts[before:] == []
