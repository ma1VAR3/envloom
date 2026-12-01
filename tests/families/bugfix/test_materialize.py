"""Materialization, pipeline and gates for bugfix variants on minilib (Docker-free)."""

import json
import shutil
import tomllib
from pathlib import Path

import pytest

from envloom.families.base import Family, VariantConstraints
from envloom.families.bugfix.config import BugfixConfig, BugfixKnobs
from envloom.families.bugfix.materializer import MaterializeError, _edit, check_units
from envloom.families.registry import clear_registry, get_family, load_entry_point_families
from envloom.gates import LeakScanGate, NopGate, OracleGate, run_task_verifier
from envloom.ids import make_task_id
from envloom.materialize.overlay import OverlayManifest
from envloom.materialize.pipeline import materialize_variant
from envloom.schemas.unit import Unit
from tests.families.bugfix.conftest import Pool


def _variant_units(pool: Pool, n: int = 4) -> list[Unit]:
    visible = pool.one_per_function(n, "visible")
    taken = {u.locus.qualname for u in visible if u.locus}
    hidden = [
        u for u in pool.one_per_function(20, "hidden") if u.locus and u.locus.qualname not in taken
    ]
    return [*visible[: n - 1], *hidden[:1]]


def test_family_satisfies_protocol(pool: Pool) -> None:
    assert isinstance(pool.family, Family)


def test_entry_point_registers_bugfix() -> None:
    clear_registry()
    try:
        assert "bugfix" in load_entry_point_families()
        assert get_family("bugfix").name == "bugfix"
    finally:
        clear_registry()


def test_materialize_is_deterministic_and_shaped(pool: Pool, tmp_path: Path) -> None:
    units = _variant_units(pool)
    spec = pool.spec(units, hint_level=2, stated_count=True)
    a = pool.family.materialize(spec, tmp_path / "a", pool.ctx)
    pool.family.materialize(spec, tmp_path / "b", pool.ctx)
    assert a.spec == spec and a.reward_modes[0] == "binary"
    assert make_task_id(tmp_path / "a") == make_task_id(tmp_path / "b")
    task = tmp_path / "a"
    toml = tomllib.loads((task / "task.toml").read_text())
    assert toml["schema_version"] == "1.4"
    assert toml["verifier"]["environment_mode"] == "separate"
    assert toml["verifier"]["environment"]["network_mode"] == "no-network"
    assert toml["environment"]["cpus"] == 2 and toml["environment"]["memory_mb"] == 4096
    assert toml["artifacts"] == ["/app/src/minilib", "/app/tests"]
    assert toml["metadata"]["unit_ids"] == list(spec.unit_ids)
    manifest = OverlayManifest.model_validate_json((task / "environment/overlay.json").read_text())
    assert {f.path for f in manifest.files} <= {
        "src/minilib/mathutil.py",
        "src/minilib/stack.py",
        "src/minilib/textutil.py",
    }
    assert not (task / "environment/app").exists()
    assert sorted(p.name for p in (task / "environment").iterdir()) == [
        "Dockerfile",
        "overlay",
        "overlay.json",
    ]
    instruction = (task / "instruction.md").read_text()
    assert f"exactly {len(units)} regressions" in instruction
    assert "Affected functions" in instruction
    for path in task.rglob("*"):
        if path.is_file():
            text = path.read_bytes()
            assert str(Path.home()).encode() not in text
            assert str(tmp_path).encode() not in text


def test_hint_levels_change_instruction(pool: Pool, tmp_path: Path) -> None:
    units = _variant_units(pool, 2)
    texts = []
    for level in range(4):
        spec = pool.spec(units, hint_level=level)
        pool.family.materialize(spec, tmp_path / str(level), pool.ctx)
        texts.append((tmp_path / str(level) / "instruction.md").read_text())
    assert "## Hints" not in texts[0]
    assert "modules" in texts[1] and "Affected functions" not in texts[1]
    assert "Failing bundled tests" in texts[3]
    assert "regressions." not in texts[0]  # stated_count defaults to false


def test_pipeline_gates_pass_and_task_record(pool: Pool, tmp_path: Path) -> None:
    units = _variant_units(pool)
    decoy = next(
        d
        for d in pool.validated("decoy")
        if d.locus and d.locus.qualname not in {u.locus.qualname for u in units if u.locus}
    )
    spec = pool.spec([*units, decoy], decoys=1)
    outcome = materialize_variant(pool.family, spec, pool.ctx, tmp_path / "tasks")
    gates = {g.name: g for g in outcome.task.gates}
    assert all(g.passed for g in gates.values()), {n: g.details_ref for n, g in gates.items()}
    assert set(gates) >= {
        "build",
        "leak_scan",
        "license",
        "nop",
        "oracle",
        "unit_nop",
        "partial_oracle",
        "bugfix_leak",
        "resources",
        "determinism",
    }
    task = outcome.task
    assert task.status == "valid"
    assert outcome.task_dir == tmp_path / "tasks" / task.task_id
    assert task.task_id == make_task_id(outcome.task_dir)
    assert task.units == list(spec.unit_ids)
    assert task.resources.timeout_verifier_s == 1320
    again = materialize_variant(pool.family, spec, pool.ctx, tmp_path / "tasks", run_gates=False)
    assert again.task.task_id == task.task_id and again.task.gates == []
    with pytest.raises(ValueError, match="does not match"):
        materialize_variant(
            pool.family, spec.model_copy(update={"family": "x"}), pool.ctx, tmp_path / "t2"
        )


def test_gates_catch_broken_tasks(pool: Pool, tmp_path: Path) -> None:
    spec = pool.spec(_variant_units(pool, 2))
    task = tmp_path / "task"
    pool.family.materialize(spec, task, pool.ctx)
    # A fix leaked into the agent tree: the overlay ships the clean code.
    broken = tmp_path / "leaky"
    shutil.copytree(task, broken)
    (broken / "environment/overlay/x.pyc").write_bytes(b"u-0123456789ab")
    leak = LeakScanGate().check(broken, pool.ctx)
    assert not leak.passed and "forbidden file" in (leak.details_ref or "")
    # An oracle that does nothing fails the oracle gate; nop then still passes.
    noop = tmp_path / "noop"
    shutil.copytree(task, noop)
    (noop / "solution/fix.patch").write_text("")
    assert not OracleGate().check(noop, pool.ctx).passed
    assert NopGate().check(noop, pool.ctx).passed
    # A verifier config pointing at a missing package is an infra error, never a score.
    cfg_path = noop / "tests/verifier_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["package_dir"] = "src/missing"
    cfg_path.write_text(json.dumps(cfg))
    res = run_task_verifier(noop, pool.ctx)
    assert res.output is not None and res.output.infra_error_kind == "missing_output"
    assert not NopGate().check(noop, pool.ctx).passed


def test_check_units_rejects_bad_specs(pool: Pool) -> None:
    units = _variant_units(pool, 3)
    spec = pool.spec(units)
    knobs = BugfixKnobs()
    check_units(spec, units, VariantConstraints(), knobs)
    with pytest.raises(MaterializeError, match="outside"):
        check_units(spec, units, VariantConstraints(max_units=2), knobs)
    with pytest.raises(MaterializeError, match="hidden fraction"):
        check_units(spec, units, VariantConstraints(max_hidden_fraction=0.0), knobs)
    with pytest.raises(MaterializeError, match="visible"):
        check_units(spec, units, VariantConstraints(require_visible=5), knobs)
    with pytest.raises(MaterializeError, match="decoys"):
        check_units(spec, units, VariantConstraints(), BugfixKnobs(decoys=1))
    with pytest.raises(MaterializeError, match="exclusivity"):
        check_units(spec, [units[0], units[0]], VariantConstraints(), knobs)
    other = units[0].model_copy(update={"repo_asset_version": "ra-ffffffffffff"})
    with pytest.raises(MaterializeError, match="another repo"):
        check_units(spec, [other], VariantConstraints(), knobs)
    rejected = units[0].model_copy(update={"status": "rejected"})
    with pytest.raises(MaterializeError, match="not a validated"):
        check_units(spec, [rejected], VariantConstraints(), knobs)


def test_masked_units_are_dropped(pool: Pool, tmp_path: Path) -> None:
    """A broken ``__init__`` masks a ``push`` bug: the spec is re-derived without it."""
    init = next(
        u
        for u in pool.validated()
        if u.locus
        and u.locus.qualname == "BoundedStack.__init__"
        and u.evidence["op"] == "drop_stmt"
    )
    # The push bug must still read ``self.capacity`` so the broken ``__init__`` hides it; a push
    # mutant that deletes the capacity check would make both units unobservable instead.
    push = next(
        u
        for u in pool.validated()
        if u.locus
        and u.locus.qualname == "BoundedStack.push"
        and "self.capacity" in str(_edit(u)["shipped"])
    )
    spec = pool.spec([init, push])
    result = pool.family.materialize(spec, tmp_path / "t", pool.ctx)
    assert result.spec.unit_ids == (init.unit_id,)
    assert result.spec.variant_id != spec.variant_id
    assert result.notes == [f"dropped masked units: {push.unit_id}"]
    ctx = pool.ctx
    original = ctx._family_config
    ctx._family_config = {**original, "interaction": {"on_masked": "reject"}}
    try:
        with pytest.raises(MaterializeError, match="masked"):
            pool.family.materialize(spec, tmp_path / "r", ctx)
    finally:
        ctx._family_config = original


def test_materialize_errors(pool: Pool, tmp_path: Path) -> None:
    spec = pool.spec(_variant_units(pool, 1))
    (tmp_path / "full").mkdir()
    (tmp_path / "full/x").write_text("x")
    with pytest.raises(MaterializeError, match="not empty"):
        pool.family.materialize(spec, tmp_path / "full", pool.ctx)
    with pytest.raises(MaterializeError, match="family"):
        pool.family.materialize(spec.model_copy(update={"family": "x"}), tmp_path / "x", pool.ctx)


def test_family_members(pool: Pool, tmp_path: Path) -> None:
    fam = pool.family
    assert fam.knob_directions() == {
        "stated_count": "harder_down",
        "hint_level": "harder_down",
        "decoys": "harder_up",
    }
    assert set(fam.knob_schema().model_fields) == {"stated_count", "hint_level", "decoys"}
    assert fam.config_model() is BugfixConfig
    assert fam.constraints().max_units == 60
    assert fam.composition("binary").name == "all"
    assert fam.composition("fraction").name == "fraction"
    with pytest.raises(ValueError):
        fam.composition("weird")
    assert list(fam.reward_modes()) == ["binary", "fraction", "vector"]
    unit = pool.validated()[0]
    assert fam.unit_features(unit)["repo_id"] == unit.repo_id
    spec = pool.spec(_variant_units(pool, 2), hint_level=1)
    moves = {n.move for n in fam.neighbors(spec)}
    assert {"hint_up", "hint_down", "toggle_stated_count"} <= moves
    assert sum(m.startswith("drop_unit:") for m in moves) == 2
    assert "2 regressions" in fam.describe(spec) and "hint_level=1" in fam.describe(spec)
    profile = pool.ctx.repo(spec.repo_id)
    assert fam.eligible(profile) == (True, "eligible")
    low_docs = profile.model_copy(
        update={"docs": profile.docs.model_copy(update={"api_doc_coverage": 0.0})}
    )
    ok, reason = fam.eligible(low_docs)
    assert ok and "visible-detectable" in reason
    no_tests = profile.model_copy(update={"tests": profile.tests.model_copy(update={"total": 0})})
    assert fam.eligible(no_tests) == (False, "no tests")
    task = tmp_path / "t"
    fam.materialize(spec, task, pool.ctx)
    res = run_task_verifier(task, pool.ctx)
    assert res.output is not None
    out_dir = tmp_path / "logs"
    out_dir.mkdir()
    (out_dir / "units.json").write_text(res.raw_units_json or "")
    assert fam.parse_results(out_dir) == res.output


def test_config_rejects_unknown_operator() -> None:
    with pytest.raises(ValueError, match="unknown mutation operators"):
        BugfixConfig.model_validate({"operators": ["nope"]})
