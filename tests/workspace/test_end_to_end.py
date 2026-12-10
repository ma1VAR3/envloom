"""Phase 1 end to end on minilib: onboard, accept, build assets, sample, materialize.

Runs on the unsafe local sandbox (no Docker), so it exercises the wiring between onboarding, the
three families, materialization, gates, storage, catalog and events, not container isolation.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from envloom.errors import EnvloomError
from envloom.workspace import Workspace

FAMILIES = ("bugfix", "testwrite", "reconstruct")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, minilib_src_module: Path) -> Iterator[Any]:
    tmp = tmp_path_factory.mktemp("e2e")
    events: list[Any] = []
    ws = Workspace.init(
        tmp / "ws",
        config={
            "seed": 7,
            "resources": {"local_cache_dir": str(tmp / "cache")},
            "backends": {"sandbox": {"kind": "unsafe_local"}},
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
        },
    )
    ws.subscribe(events.append)
    onboard = ws.onboard([str(minilib_src_module)], visibility="public").wait()
    assert isinstance(onboard, dict) and onboard["failed"] == {}
    repo_ids = onboard["repo_ids"]
    assert isinstance(repo_ids, list) and len(repo_ids) == 1
    repo_id = str(repo_ids[0])
    ws.accept([repo_id])
    result = ws.build_assets(FAMILIES).wait()
    yield ws, repo_id, result, events
    ws.close()


@pytest.fixture(scope="module")
def minilib_src_module() -> Path:
    return Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"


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
