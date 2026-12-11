"""The synthetic workspace end to end: create, sample specs, materialize, simulated rollouts."""

from pathlib import Path

import pytest

from envloom.errors import EnvloomError
from envloom.families.base import uses_common_gates
from envloom.families.registry import get_family
from envloom.ids import canonical_json, make_task_id
from envloom.schemas.variant import VariantSpec
from envloom.sim import (
    SYNTHETIC_FAMILY,
    SimulatedStudent,
    SimWorld,
    StudentConfig,
    SyntheticFamily,
    TrainingCurve,
    create_synthetic_workspace,
    load_world,
    materialize_synthetic,
    render_stub_task,
    stub_task_id,
)
from envloom.workspace import Workspace
from envloom.workspace.ops import build_family_assets
from tests.fakes import MemoryCatalog, MemoryStorage
from tests.sim.conftest import SMALL


def test_workspace_holds_the_world(synthetic_ws: Workspace, world: SimWorld) -> None:
    repos = synthetic_ws.catalog.list_repos(status="accepted")
    assert [r.repo_id for r in repos] == sorted(world.repo_ids)
    units = synthetic_ws.catalog.list_units(family=SYNTHETIC_FAMILY, status="validated")
    assert sorted(u.unit_id for u in units) == sorted(u.unit_id for u in world.units)
    assert list(synthetic_ws.config.families) == [SYNTHETIC_FAMILY]
    assert synthetic_ws.config.teacher.families_mix == {SYNTHETIC_FAMILY: 1.0}
    assert synthetic_ws.eligibility(world.repo_ids[0]) == {
        SYNTHETIC_FAMILY: (True, "synthetic repository")
    }
    assert synthetic_ws.storage.exists(f"assets/{world.repo_ids[0]}/synthetic/pool.json")
    assert synthetic_ws.storage.exists(f"repos/{world.repo_ids[0]}/profile.json")
    assert canonical_json(load_world(synthetic_ws).truth.model_dump(mode="json")) == canonical_json(
        world.truth.model_dump(mode="json")
    )


def test_end_to_end_sample_materialize_rollout(synthetic_ws: Workspace, world: SimWorld) -> None:
    repo = world.repo_ids[0]
    specs = synthetic_ws.sample_specs(SYNTHETIC_FAMILY, repo, n=4, units_per_task=2, seed=1)
    assert len(specs) == 4
    student = SimulatedStudent(world, StudentConfig(seed=1, curve=TrainingCurve()))
    task = materialize_synthetic(synthetic_ws, specs[0])
    assert task.status == "valid" and task.task_id == stub_task_id(specs[0])
    assert synthetic_ws.catalog.find_task(specs[0].variant_id) == task
    assert synthetic_ws.storage.exists(f"{task.path}/tests/sim.json")

    results = student.run([task, *specs[1:]], group_size=4)
    assert len(results) == 16 and results[0].task_id == task.task_id
    synthetic_ws.catalog.add_rollouts(results)
    assert len(synthetic_ws.catalog.list_rollouts(task_id=task.task_id)) == 4
    student.train(results)
    assert student.advance() == "sim-v1"


def test_materialization_is_deterministic_and_matches_stub_id(
    synthetic_ws: Workspace, world: SimWorld, tmp_path: Path
) -> None:
    spec = synthetic_ws.sample_specs(SYNTHETIC_FAMILY, world.repo_ids[1], n=1, seed=3)[0]
    family = SyntheticFamily()
    ids = []
    for i in range(2):
        with synthetic_ws.context(SYNTHETIC_FAMILY) as ctx:
            out = family.materialize(spec, tmp_path / f"t{i}", ctx)
            ids.append(make_task_id(out.task_dir))
    assert ids[0] == ids[1] == stub_task_id(spec)
    assert sorted(render_stub_task(spec)) == [
        "instruction.md",
        "task.toml",
        "tests/sim.json",
        "tests/test.sh",
    ]


def test_materialize_rejects_invalid_specs(synthetic_ws: Workspace, world: SimWorld) -> None:
    units = world.units_of(world.repo_ids[0])
    by_key: dict[str, list[str]] = {}
    for u in units:
        by_key.setdefault(u.exclusivity_keys[0], []).append(u.unit_id)
    shared = next(ids for ids in by_key.values() if len(ids) > 1)
    first = units[0]

    def spec(ids: list[str], **knobs: int) -> VariantSpec:
        return VariantSpec.create(
            repo_id=first.repo_id,
            repo_asset_version=first.repo_asset_version,
            family=SYNTHETIC_FAMILY,
            family_version="1",
            unit_ids=ids,
            knobs=knobs,
        )

    with pytest.raises(EnvloomError, match="exclusivity"):
        materialize_synthetic(synthetic_ws, spec(shared[:2]))
    with pytest.raises(EnvloomError, match="knobs"):
        materialize_synthetic(synthetic_ws, spec([first.unit_id], hint_level=9))


def test_build_assets_is_idempotent(synthetic_ws: Workspace, world: SimWorld) -> None:
    out = build_family_assets(synthetic_ws, [SYNTHETIC_FAMILY])
    pools = out["pools"]
    assert isinstance(pools, list)
    assert [p["units_validated"] for p in pools if isinstance(p, dict)] == [12, 12, 12]
    assert len(synthetic_ws.catalog.list_units(family=SYNTHETIC_FAMILY)) == len(world.units)


def test_reopen_and_in_memory_backends(tmp_path: Path) -> None:
    cache = {"resources": {"local_cache_dir": str(tmp_path / "cache")}}
    with create_synthetic_workspace(
        "memory-ws", SMALL, config=cache, storage=MemoryStorage(), catalog=MemoryCatalog()
    ) as ws:
        assert len(ws.catalog.list_units()) == 36
    with create_synthetic_workspace(tmp_path / "ws", SMALL, config=cache):
        pass
    with Workspace.open(tmp_path / "ws", overrides=cache) as again:
        assert load_world(again).truth == SimWorld.generate(SMALL).truth


def test_family_registered_through_entry_point() -> None:
    family = get_family(SYNTHETIC_FAMILY)
    assert isinstance(family, SyntheticFamily)
    assert family.knob_directions() == {
        "hint_level": "harder_down",
        "stated_count": "harder_down",
        "decoys": "harder_up",
    }
    assert family.composition("binary").name == "all"
    assert family.composition("fraction").name == "fraction"
    with pytest.raises(ValueError):
        family.composition("vector")


def test_family_helpers(world: SimWorld) -> None:
    family = SyntheticFamily()
    unit = world.units[0]
    spec = VariantSpec.create(
        repo_id=unit.repo_id,
        repo_asset_version=unit.repo_asset_version,
        family=SYNTHETIC_FAMILY,
        family_version="1",
        unit_ids=[unit.unit_id],
    )
    moves = {n.move: n.spec.knobs for n in family.neighbors(spec)}
    assert set(moves) == {"decoys+1", "hint_level+1", "stated_count_toggle"}
    assert moves["hint_level+1"]["hint_level"] == 1
    assert "1 units" in family.describe(spec)
    assert family.unit_features(unit) == unit.features
    assert family.eligible(world.repos[0])[0]


def test_build_assets_needs_a_world(tmp_path: Path, world: SimWorld) -> None:
    cfg = {
        "families": {SYNTHETIC_FAMILY: {}},
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
    }
    with Workspace.init(tmp_path / "ws", config=cfg) as ws:
        ws.catalog.upsert_repo(world.repos[0])
        with pytest.raises(EnvloomError, match="world is not set"):
            build_family_assets(ws, [SYNTHETIC_FAMILY])


def test_materialize_with_gates_opts_out_of_common_gates(synthetic_ws: Workspace) -> None:
    """The synthetic family has no repo image: only a verifier-free determinism check runs."""
    assert not uses_common_gates(SyntheticFamily())
    repo_id = synthetic_ws.catalog.list_repos(status="accepted")[0].repo_id
    (spec,) = synthetic_ws.sample_specs(SYNTHETIC_FAMILY, repo_id, n=1, units_per_task=2)
    task = synthetic_ws.materialize(spec)  # run_gates=True, check_determinism=True
    assert task.status == "valid"
    assert [(g.name, g.passed) for g in task.gates] == [("determinism", True)]
    assert task.task_id == stub_task_id(spec)
