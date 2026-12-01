"""Exit criteria and behavior of the reconstruct family on minilib (UnsafeLocalSandbox)."""

import json
import shutil
from pathlib import Path

import pytest

from envloom.errors import EnvloomError
from envloom.families.base import Family
from envloom.families.composition import AllUnitsRule, FractionRule
from envloom.families.reconstruct import ReconstructFamily
from envloom.families.reconstruct.gates import LeakScanGate, NopGate, OracleGate
from envloom.ids import make_task_id
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from tests.fakes import FixtureContext, minilib_profile
from tests.families.reconstruct.conftest import MakeSpec, agent_view, with_config

FUNCS = ["clamp", "count_words", "BoundedStack.pop"]


def test_is_a_family(family: ReconstructFamily) -> None:
    assert isinstance(family, Family)
    assert family.config_model()().model_dump()["enabled"] is True
    assert set(family.knob_directions()) == set(family.knob_schema().model_fields)


def test_eligibility(family: ReconstructFamily) -> None:
    assert family.eligible(minilib_profile()) == (True, "ok")
    profile = minilib_profile()
    no_tests = profile.model_copy(update={"tests": profile.tests.model_copy(update={"total": 0})})
    assert family.eligible(no_tests)[0] is False
    no_ctx = profile.model_copy(
        update={"coverage": profile.coverage.model_copy(update={"per_test_contexts": False})}
    )
    assert family.eligible(no_ctx)[0] is False
    no_fn = profile.model_copy(
        update={"functions": profile.functions.model_copy(update={"count": 0})}
    )
    assert family.eligible(no_fn)[0] is False


def test_build_assets_finds_removable_functions(units: dict[str, Unit]) -> None:
    assert set(units) == {
        "clamp",
        "mean",
        "is_prime",
        "BoundedStack.push",
        "BoundedStack.pop",
        "BoundedStack.peek",
        "slugify",
        "truncate",
        "count_words",
    }
    mean = units["mean"]
    assert mean.evidence["killing_tests"] == {
        "visible": [
            "tests/test_mathutil.py::test_mean",
            "tests/test_mathutil.py::test_mean_single",
        ],
        "hidden": ["tests/test_mathutil.py::test_mean_empty"],
    }
    assert mean.exclusivity_keys == ["src/minilib/mathutil.py::mean"]
    assert units["BoundedStack.pop"].observability == "hidden"
    assert mean.features["n_killing"] == 3


def test_build_assets_is_idempotent(family: ReconstructFamily, built: FixtureContext) -> None:
    before = dict(built.catalog.units)
    summary = family.build_assets(minilib_profile(), built)
    assert built.catalog.units == before
    assert summary.units_validated == 9
    assert summary.rejection_reasons == {"dunder": 2}


def test_dunders_can_be_included(tmp_path: Path, family: ReconstructFamily) -> None:
    from tests.fakes import minilib_context

    ctx = minilib_context(tmp_path, family="reconstruct", family_config={"include_dunders": True})
    summary = family.build_assets(minilib_profile(), ctx)
    # __init__ is validated; __len__ has a trivial body.
    assert summary.units_validated == 10
    assert summary.rejection_reasons == {"trivial_body": 1}


@pytest.mark.parametrize("style", ["raise", "pass", "delete"])
def test_materialize_is_deterministic_and_gates_pass(
    style: str,
    family: ReconstructFamily,
    built: FixtureContext,
    make_spec: MakeSpec,
    tmp_path: Path,
) -> None:
    spec = make_spec(FUNCS, {"stub_style": style, "keep_docstring": style != "pass"})
    a, b = tmp_path / "a", tmp_path / "b"
    result = family.materialize(spec, a, built)
    family.materialize(spec, b, built)
    assert result.spec == spec
    assert result.reward_modes == ["binary", "fraction"]
    assert make_task_id(a) == make_task_id(b)
    failed = [g.check(a, built) for g in family.gates()]
    assert [g.name for g in failed if not g.passed] == []


def test_task_layout(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    spec = make_spec(FUNCS, {"keep_tests_visible": "none", "hint_level": 2})
    family.materialize(spec, out, built)
    toml = (out / "task.toml").read_text()
    assert 'schema_version = "1.4"' in toml
    assert 'artifacts = ["/app/src/minilib"]' in toml
    assert 'environment_mode = "separate"' in toml
    assert toml.count('network_mode = "no-network"') == 3
    assert (out / "tests" / "test.sh").stat().st_mode & 0o111
    view = agent_view(out, built)
    stubbed = (view / "src/minilib/mathutil.py").read_text()
    assert "raise NotImplementedError" in stubbed
    assert '"""Limit ``value`` to ``[low, high]``."""' in stubbed
    # keep_tests_visible=none: killing tests are withheld; the hidden split never ships.
    tests = (view / "tests/test_mathutil.py").read_text()
    assert "def test_clamp_low" not in tests
    assert "def test_mean_empty" not in tests
    assert "def test_mean(" in tests
    instruction = (out / "instruction.md").read_text()
    assert "`clamp` in `src/minilib/mathutil.py`" in instruction
    assert "Bundled tests" not in instruction  # none shipped
    assert not (out / "environment/app").exists() and not (out / "tests/repo").exists()
    overlay = json.loads((out / "environment/overlay.json").read_text())
    assert overlay["repo_root"] == "/app" and overlay["delete"] == []
    assert [f["path"] for f in overlay["files"]] == [
        "src/minilib/mathutil.py",
        "src/minilib/stack.py",
        "src/minilib/textutil.py",
        "tests/test_mathutil.py",
        "tests/test_stack.py",
        "tests/test_textutil.py",
    ]
    dockerfile = (out / "environment/Dockerfile").read_text()
    assert dockerfile.startswith("FROM unsafe-local-") and "COPY overlay/ /app/" in dockerfile
    assert "COPY overlay/ /app/" in (out / "tests/Dockerfile").read_text()
    spec_json = json.loads((out / "tests/spec.json").read_text())
    assert spec_json["pythonpath"] == ". src"
    assert spec_json["packages"] == ["src/minilib"]


def test_keep_docstring_false_and_hints(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    spec = make_spec(["clamp"], {"keep_docstring": False, "hint_level": 0})
    family.materialize(spec, out, built)
    stubbed = (out / "environment/overlay/src/minilib/mathutil.py").read_text()
    assert "Limit ``value``" not in stubbed
    assert "1 function was removed" in (out / "instruction.md").read_text()
    assert "Functions to implement" not in (out / "instruction.md").read_text()


def test_partial_visibility_ships_half_the_visible_killing_tests(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    spec = make_spec(["clamp"], {"keep_tests_visible": "partial", "hint_level": 2})
    family.materialize(spec, out, built)
    tests = (agent_view(out, built) / "tests/test_mathutil.py").read_text()
    shipped = [
        n
        for n in ["inside", "low", "high", "bounds_inclusive", "invalid_range"]
        if f"def test_clamp_{n}(" in tests
    ]
    assert len(shipped) == 3  # 5 visible killing tests, 2 withheld
    assert "Bundled tests that exercise them" in (out / "instruction.md").read_text()


def test_fraction_mode_and_partial_solution(
    tmp_path: Path, family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec
) -> None:
    from envloom.families._common.localrun import run_task_verifier

    ctx = with_config(built, {"reward": {"default_mode": "fraction"}}, tmp_path / "s")
    spec = make_spec(FUNCS)
    result = family.materialize(spec, tmp_path / "t", ctx)
    assert result.reward_modes == ["fraction", "binary"]

    def restore_clamp(app: Path) -> None:
        shutil.copy(
            tmp_path / "t/tests/originals/src/minilib/mathutil.py", app / "src/minilib/mathutil.py"
        )

    out = run_task_verifier(tmp_path / "t", ctx, with_solution=False, edit_app=restore_clamp)
    assert out.output is not None
    assert out.output.reward == pytest.approx(1 / 3)
    solved = {u.unit_id: u.outcome for u in out.output.units}
    assert sorted(solved.values()) == ["solved", "unsolved", "unsolved"]
    assert out.output.regressions.count == 0


def test_agent_regression_is_reported(
    tmp_path: Path, family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec
) -> None:
    from envloom.families._common.localrun import run_task_verifier

    task = tmp_path / "t"
    family.materialize(make_spec(["clamp"]), task, built)

    def break_slugify(app: Path) -> None:
        path = app / "src/minilib/textutil.py"
        path.write_text(path.read_text().replace('.strip("-")', ""))

    out = run_task_verifier(task, built, with_solution=True, edit_app=break_slugify).output
    assert out is not None
    assert [u.outcome for u in out.units] == ["solved"]
    assert out.regressions.tests == [
        "tests/test_textutil.py::test_slugify_empty_raises",
        "tests/test_textutil.py::test_slugify_strips_edges",
    ]
    assert out.reward == 0.0


def test_leak_scan_catches_quoted_body(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    family.materialize(make_spec(["count_words"]), out, built)
    assert LeakScanGate().check(out, built).passed
    original = (out / "tests/originals/src/minilib/textutil.py").read_text()
    body = original.split('"""Number of whitespace-separated words."""')[1]
    (out / "environment/overlay/docs").mkdir(parents=True)
    with (out / "environment/overlay/docs/api.md").open("a") as fh:
        fh.write("\n```python\n" + body + "\n```\n")
    result = LeakScanGate().check(out, built)
    assert not result.passed
    assert "docs/api.md" in (result.details_ref or "")
    (out / "environment/overlay/src/minilib/__pycache__").mkdir()
    assert "__pycache__" in (LeakScanGate().check(out, built).details_ref or "")


def test_broken_oracle_fails_gate(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    family.materialize(make_spec(["clamp"]), out, built)
    shutil.rmtree(out / "solution/files")
    (out / "solution/files").mkdir()
    (out / "solution/files/.keep").write_text("")
    assert not OracleGate().check(out, built).passed
    assert NopGate().check(out, built).passed


def test_materialize_rejects_bad_specs(
    family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec, out: Path
) -> None:
    with pytest.raises(ValueError):
        family.materialize(make_spec(["clamp"], {"hint_level": 7}), out, built)
    restricted = with_config(built, {"knobs": {"stub_style": ["raise"]}}, out.parent / "r")
    with pytest.raises(EnvloomError, match="not enabled"):
        family.materialize(make_spec(["clamp"], {"stub_style": "delete"}), out, restricted)
    small = with_config(built, {"constraints": {"max_units": 1}}, out.parent / "m")
    with pytest.raises(EnvloomError, match="units"):
        family.materialize(make_spec(FUNCS), out, small)
    other = make_spec(["clamp"])
    wrong = VariantSpec.create(
        repo_id=other.repo_id,
        repo_asset_version=other.repo_asset_version,
        family="reconstruct",
        family_version="9.9",
        unit_ids=other.unit_ids,
    )
    with pytest.raises(EnvloomError):
        family.materialize(wrong, out, built)


def test_composition_modes_and_parse(family: ReconstructFamily, tmp_path: Path) -> None:
    assert isinstance(family.composition("binary"), AllUnitsRule)
    assert isinstance(family.composition("fraction"), FractionRule)
    with pytest.raises(ValueError):
        family.composition("vector")
    assert family.reward_modes() == ["binary", "fraction"]
    (tmp_path / "units.json").write_text(
        json.dumps({"reward_mode": "binary", "reward": 1.0, "units": []})
    )
    assert family.parse_results(tmp_path).reward == 1.0


def test_neighbors_and_describe(family: ReconstructFamily, make_spec: MakeSpec) -> None:
    spec = make_spec(FUNCS, {"stub_style": "pass"})
    moves = {n.move for n in family.neighbors(spec)}
    assert {"stub_style:pass->raise", "stub_style:pass->delete", "hint_level:1->2"} <= moves
    assert sum(m.startswith("drop:") for m in moves) == 3
    assert all(n.spec.variant_id != spec.variant_id for n in family.neighbors(spec))
    assert family.neighbors(make_spec(["clamp"]))  # knob moves only
    assert not any(n.move.startswith("drop:") for n in family.neighbors(make_spec(["clamp"])))
    text = family.describe(spec)
    assert "3 function(s)" in text and "stub=pass" in text
    assert family.unit_features(_unit(family)) == {"x": 1}


def _unit(family: ReconstructFamily) -> Unit:
    return Unit.model_validate(
        {
            "unit_id": "u-000000000000",
            "repo_id": "r-x-00000000",
            "repo_asset_version": "ra-000000000000",
            "family": family.name,
            "family_version": family.version,
            "kind": "removed_function",
            "features": {"x": 1},
            "source": "other",
            "provenance": {"generator": "g", "seed_path": "s"},
        }
    )


def test_deleting_the_package_does_not_restore_originals(
    tmp_path: Path, family: ReconstructFamily, built: FixtureContext, make_spec: MakeSpec
) -> None:
    """Harbor skips missing artifacts; the verifier image still holds the stubs, not originals."""
    from envloom.families._common.localrun import run_task_verifier

    task = tmp_path / "t"
    family.materialize(make_spec(["clamp"]), task, built)

    def delete_package(app: Path) -> None:
        shutil.rmtree(app / "src/minilib")

    out = run_task_verifier(task, built, with_solution=False, edit_app=delete_package).output
    assert out is not None
    assert out.reward == 0.0 and [u.outcome for u in out.units] == ["unsolved"]
