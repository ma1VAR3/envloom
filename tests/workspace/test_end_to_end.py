"""Phase 1 end to end on minilib: onboard, accept, build assets, sample, materialize.

Runs on the unsafe local sandbox (no Docker), so it exercises the wiring between onboarding, the
three families, materialization, gates, storage, catalog and events, not container isolation.
The ``remote`` variant (``docker`` marker) runs the same flow on an S3-compatible store
(SeaweedFS) with a PostgreSQL catalog; the ``norename`` variant (``slow``) runs it on an
in-memory object store that refuses rename, move and copy (``docs/17`` §6 E-22); the ``slow``
rebuild test checks that a second workspace with the same seed produces byte-identical tasks
(``docs/14`` Phase 1 exit criteria).
"""

import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from envloom.errors import EnvloomError
from envloom.storage import FsspecStorage, WorkingSetCache
from envloom.workspace import Workspace, WorkspaceCredentials
from tests.catalog.conftest import PG_PASSWORD, postgres_port  # noqa: F401 - fixture
from tests.storage.conftest import S3_BUCKET, s3_endpoint  # noqa: F401 - fixture
from tests.storage.no_rename_fs import NoRenameFileSystem

FAMILIES = ("bugfix", "testwrite", "reconstruct")
MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"


def _config(cache: Path, backends: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "seed": 7,
        "resources": {"local_cache_dir": str(cache)},
        "backends": {"sandbox": {"kind": "unsafe_local"}, **backends},
        "onboarding": {"flaky_reruns": 2},
        # Offline: the Tier-2 roles that are on by default (docs/10) need an API key.
        "families": {
            "bugfix": {
                "llm": {
                    "grounding_judges": {"enabled": False},
                    "naturalize": {"enabled": False},
                },
                # Keep the default suite fast: a few functions, few mutants each.
                "assets": {"max_functions": 4, "max_candidates_per_function": 3},
                "allow_ungrounded_hidden": True,
            },
            "testwrite": {},
            "reconstruct": {},
        },
    }


def _onboard_and_build(ws: Workspace) -> tuple[str, Any]:
    onboard = ws.onboard([str(MINILIB)], visibility="public").wait()
    assert isinstance(onboard, dict) and onboard["failed"] == {}
    repo_ids = onboard["repo_ids"]
    assert isinstance(repo_ids, list) and len(repo_ids) == 1
    repo_id = str(repo_ids[0])
    ws.accept([repo_id])
    return repo_id, ws.build_assets(FAMILIES).wait()


@pytest.fixture(
    scope="module",
    params=[
        "local",
        pytest.param("norename", marks=pytest.mark.slow),
        pytest.param("remote", marks=pytest.mark.docker),
    ],
)
def built(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Any]:
    tmp = tmp_path_factory.mktemp("e2e")
    location: str | Path = tmp / "ws"
    backends: dict[str, Any] = {}
    credentials = None
    if request.param == "remote":
        import psycopg

        endpoint = request.getfixturevalue("s3_endpoint")
        port = request.getfixturevalue("postgres_port")
        db = f"e2e_{uuid.uuid4().hex[:12]}"
        base = f"postgresql://postgres:{PG_PASSWORD}@127.0.0.1:{port}"
        with psycopg.connect(f"{base}/postgres", autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{db}"')
        location = f"s3://{S3_BUCKET}/e2e-{uuid.uuid4().hex[:8]}"
        backends = {
            "storage": {"kind": "s3", "options": {"endpoint_url": endpoint}},
            "catalog": {"url": f"postgresql://postgres@127.0.0.1:{port}/{db}"},
        }
        credentials = WorkspaceCredentials(catalog_options={"password": PG_PASSWORD})
    storage = None
    fs: NoRenameFileSystem | None = None
    if request.param == "norename":
        # An object store without rename (docs/17 §6 E-22): the whole flow must work on it.
        fs = NoRenameFileSystem()
        location = f"norename://e2e-{uuid.uuid4().hex[:8]}"
        storage = FsspecStorage(
            location, fs=fs, local_cache=WorkingSetCache(tmp / "cache", max_bytes=10**9)
        )
        backends = {"catalog": {"url": f"sqlite:///{tmp}/catalog.sqlite"}}
    events: list[Any] = []
    ws = Workspace.init(
        location,
        config=_config(tmp / "cache", backends),
        credentials=credentials,
        storage=storage,
    )
    ws.subscribe(events.append)
    repo_id, result = _onboard_and_build(ws)
    yield ws, repo_id, result, events
    ws.close()
    if fs is not None:
        assert fs.attempts == []


def test_assets_built_for_all_families(built: Any) -> None:
    ws, repo_id, result, _ = built
    assert result["skipped"] == []
    pools = {p["family"]: p for p in result["pools"]}
    assert sorted(pools) == sorted(FAMILIES)
    for family in FAMILIES:
        assert pools[family]["units_validated"] > 0, pools[family]
        assert ws.storage.exists(f"assets/{repo_id}/{family}/pool.json")
    assert all(ok for ok, _ in ws.eligibility(repo_id).values())


def test_build_requires_accepted_repos(built: Any) -> None:
    ws, repo_id, _, _ = built
    ws.reject([repo_id])
    try:
        with pytest.raises(EnvloomError, match="not accepted"):
            ws.build_assets(["bugfix"], repo_ids=[repo_id]).wait()
    finally:
        ws.accept([repo_id])


@pytest.mark.parametrize("family", FAMILIES)
def test_sample_and_materialize(built: Any, family: str) -> None:
    ws, repo_id, _, events = built
    specs = ws.sample_specs(family, repo_id, n=2)
    assert specs and specs == ws.sample_specs(family, repo_id, n=2)  # deterministic
    task = ws.materialize(specs[0])
    assert task.status == "valid", [g for g in task.gates if not g.passed]
    assert ws.storage.exists(f"{task.path}/task.toml")
    assert ws.catalog.find_task(specs[0].variant_id) == task
    assert ws.materialize(specs[0]) == task  # content-addressed: reused, not rebuilt
    ws.events.flush()
    kinds = {(e.type, getattr(e.payload, "task_id", None)) for e in events}
    assert ("materialized", task.task_id) in kinds
    assert ("gate_result", task.task_id) in kinds


def test_difficulty_model_predicts_every_family(built: Any) -> None:
    ws, repo_id, _, _ = built
    model = ws.difficulty_model(publish_events=False)
    model.advance("v0", 0)
    for family in FAMILIES:
        spec = ws.sample_specs(family, repo_id, n=1)[0]
        pred = model.predict(spec)
        assert 0.0 < pred.p_mean < 1.0, family
        info = model._info  # the workspace lookup: features from Family.unit_features
        assert info.unit_features(spec.unit_ids[0]) is not None
    composition = {f: model._composition(f) for f in FAMILIES}
    assert composition == {"bugfix": "all", "testwrite": "fraction", "reconstruct": "all"}


def _task_bytes(ws: Workspace, prefix: str) -> dict[str, bytes]:
    root = prefix.rstrip("/") + "/"
    return {k.removeprefix(root): ws.storage.read_bytes(k) for k in ws.storage.list_keys(root)}


@pytest.mark.slow
def test_rebuild_in_fresh_workspace_is_byte_identical(built: Any, tmp_path: Path) -> None:
    ws, repo_id, _, _ = built
    with Workspace.init(tmp_path / "ws2", config=_config(tmp_path / "cache2", {})) as again:
        repo_id2, _ = _onboard_and_build(again)
        assert repo_id2 == repo_id
        for family in FAMILIES:
            spec = ws.sample_specs(family, repo_id, n=1)[0]
            assert again.sample_specs(family, repo_id, n=1)[0] == spec
            first, second = ws.materialize(spec), again.materialize(spec)
            assert first.task_id == second.task_id
            a, b = _task_bytes(ws, first.path), _task_bytes(again, second.path)
            assert a
            assert a == b, sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
