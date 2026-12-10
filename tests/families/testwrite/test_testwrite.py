"""Exit criteria and behavior of the testwrite family on minilib (UnsafeLocalSandbox)."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from envloom.errors import EnvloomError
from envloom.families.base import Family
from envloom.families.composition import FractionRule
from envloom.families.testwrite import TestwriteFamily
from envloom.families.testwrite.assets import default_generator
from envloom.families.testwrite.family import ThresholdFractionRule
from envloom.families.testwrite.materialize import scope_target
from envloom.gates.harness import run_task_verifier
from envloom.ids import make_task_id
from envloom.schemas.unit import Unit
from envloom.schemas.verifier import VerifierOutput
from tests.fakes import FixtureContext, minilib_context, minilib_profile
from tests.families.testwrite.conftest import MATH, STACK, TEXT, MakeSpec, agent_view, with_config

GOOD_TESTS = """\
import pytest

from minilib.mathutil import clamp, is_prime, mean


def test_clamp():
    assert [clamp(v, 0, 10) for v in (-1, 0, 5, 10, 11)] == [0, 0, 5, 10, 10]
    with pytest.raises(ValueError):
        clamp(1, 5, 0)
    assert clamp(3, 3, 3) == 3


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5
    assert mean([7]) == 7
    with pytest.raises(ValueError):
        mean([])


def test_small_numbers():
    assert [n for n in range(-3, 30) if is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


def test_squares():
    for n in (4, 9, 25, 49, 121):
        assert not is_prime(n)
"""

BRITTLE_TESTS = """\
import inspect

from minilib import mathutil


def test_behavior():
    assert mathutil.is_prime(7)


def test_source_text():
    assert "i = 2" in inspect.getsource(mathutil.is_prime)
"""

FAILING_TESTS = """\
from minilib.mathutil import is_prime


def test_wrong():
    assert is_prime(4)
"""


def _agent_writes(text: str) -> Callable[[Path], None]:
    def edit(app: Path) -> None:
        path = app / "tests/generated/test_agent.py"
        path.write_text(text)
        (app / "tests/generated/conftest.py").write_text("raise SystemExit(3)\n")

    return edit


def _grade(task: Path, ctx: FixtureContext, text: str) -> VerifierOutput:
    out = run_task_verifier(task, ctx, oracle=False, modify_app=_agent_writes(text)).output
    assert out is not None
    return out


def test_is_a_family(family: TestwriteFamily) -> None:
    assert isinstance(family, Family)
    assert set(family.knob_directions()) == set(family.knob_schema().model_fields)
    assert family.eligible(minilib_profile()) == (True, "ok")
    p = minilib_profile()
    assert not family.eligible(
        p.model_copy(update={"tests": p.tests.model_copy(update={"total": 0})})
    )[0]


def test_default_generator_is_the_shared_libcst_generator() -> None:
    from envloom.mutation.operators import LibcstMutantGenerator

    assert isinstance(default_generator(), LibcstMutantGenerator)


def test_build_assets_with_the_real_generator(tmp_path: Path) -> None:
    ctx = minilib_context(
        tmp_path, family="testwrite", family_config={"operators": ["cmp_swap", "off_by_one"]}
    )
    summary = TestwriteFamily().build_assets(minilib_profile(), ctx)
    assert summary.units_validated > 0
    units = ctx.catalog.list_units(family="testwrite", status="validated")
    assert {u.features["op"] for u in units} <= {"cmp_swap", "off_by_one"}


def test_build_assets_keeps_killed_mutants(
    family: TestwriteFamily, built: FixtureContext, units: list[Unit]
) -> None:
    assert len(units) == 13
    for u in units:
        assert u.kind == "mutant" and u.source == "ast_mutation"
        assert u.evidence["killing_tests"]
        assert u.evidence["rewrite_level"] == "full"
        assert u.exclusivity_keys == []
    rejected = built.catalog.list_units(family="testwrite", status="rejected")
    assert {r for u in rejected for r in u.rejection_reasons} == {"survived"}
    before = dict(built.catalog.units)
    summary = family.build_assets(minilib_profile(), built)
    assert built.catalog.units == before
    assert summary.units_validated == 13


def test_build_rejects_uncovered_mutants(tmp_path: Path, family: TestwriteFamily) -> None:
    ctx = minilib_context(tmp_path, family="testwrite", family_config={"operators": ["cmp_swap"]})
    summary = family.build_assets(minilib_profile(), ctx)
    assert summary.units_validated > 0
    assert set(summary.rejection_reasons) <= {"survived", "uncovered"}


def test_max_mutants_per_function(tmp_path: Path, family: TestwriteFamily) -> None:
    ctx = minilib_context(
        tmp_path, family="testwrite", family_config={"max_mutants_per_function": 1}
    )
    family.build_assets(minilib_profile(), ctx)
    per_fn: dict[str, int] = {}
    for u in ctx.catalog.list_units(family="testwrite"):
        assert u.locus is not None
        per_fn[u.locus.qualname] = per_fn.get(u.locus.qualname, 0) + 1
    assert max(per_fn.values()) == 1


@pytest.mark.parametrize("visibility", ["white_box", "black_box"])
def test_materialize_is_deterministic_and_gates_pass(
    visibility: str,
    family: TestwriteFamily,
    built: FixtureContext,
    make_spec: MakeSpec,
    tmp_path: Path,
) -> None:
    spec = make_spec(MATH, {"visibility": visibility, "hint_level": 2})
    a, b = tmp_path / "a", tmp_path / "b"
    result = family.materialize(spec, a, built)
    family.materialize(spec, b, built)
    assert result.reward_modes == ["fraction", "binary"]
    assert make_task_id(a) == make_task_id(b)
    failed = [g.check(a, built) for g in family.gates()]
    assert [g.name for g in failed if not g.passed] == []


def test_task_layout_white_box(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    task = tmp_path / "t"
    family.materialize(make_spec(MATH, {"hint_level": 2}), task, built)
    toml = (task / "task.toml").read_text()
    assert 'artifacts = ["/app/tests/generated"]' in toml
    app = agent_view(task, built)
    assert (app / "tests/generated/README.md").exists()
    tests = (app / "tests/test_mathutil.py").read_text()
    assert "def test_is_prime_true" not in tests  # killing tests withheld
    assert "def test_clamp_low" in tests  # full_minus_scope keeps the rest
    oracle = task / "solution/files/tests/generated/test_withheld_tests_test_mathutil.py"
    assert "def test_is_prime_true" in oracle.read_text()
    assert "def test_clamp_low" not in oracle.read_text()
    instruction = (task / "instruction.md").read_text()
    assert "`minilib.mathutil`" in instruction
    assert "- `is_prime`: " in instruction
    assert "boundary" in instruction
    assert (task / "tests/rewrite" / MATH).read_text() != (app / MATH).read_text()


def test_task_layout_black_box(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    task = tmp_path / "t"
    family.materialize(make_spec(TEXT, {"visibility": "black_box"}), task, built)
    app = agent_view(task, built)
    assert not (app / TEXT).exists()
    stub = (app / f"{TEXT}i").read_text()
    assert 'def truncate(text: str, width: int, suffix: str = "...") -> str:' in stub
    assert "keep = width" not in stub
    assert TEXT in json.loads((task / "environment/overlay.json").read_text())["delete"]
    assert (task / "tests/overlay.json").exists()
    dockerfile = (task / "environment/Dockerfile").read_text()
    assert "AS impl" in dockerfile and f"/app/{TEXT}c" in dockerfile
    assert "not available as source" in (task / "instruction.md").read_text()


@pytest.mark.parametrize(
    ("existing", "present", "absent"),
    [
        ("full_minus_scope", ["test_clamp_low", "test_count_words("], ["test_is_prime_true"]),
        ("partial", ["test_count_words("], ["test_clamp_low", "test_is_prime_true"]),
        ("none", [], ["test_count_words(", "test_clamp_low"]),
    ],
)
def test_existing_tests_knob(
    existing: str,
    present: list[str],
    absent: list[str],
    family: TestwriteFamily,
    built: FixtureContext,
    make_spec: MakeSpec,
    tmp_path: Path,
) -> None:
    task = tmp_path / "t"
    family.materialize(make_spec(MATH, {"existing_tests": existing}), task, built)
    text = "".join(p.read_text() for p in sorted((agent_view(task, built) / "tests").glob("*.py")))
    for name in present:
        assert f"def {name}" in text
    for name in absent:
        assert f"def {name}" not in text


def test_scopes(
    family: TestwriteFamily,
    built: FixtureContext,
    make_spec: MakeSpec,
    units: list[Unit],
    tmp_path: Path,
) -> None:
    spec = make_spec(MATH, {"scope": "function"}, qualname="is_prime")
    family.materialize(spec, tmp_path / "f", built)
    assert "the function `is_prime`" in (tmp_path / "f/instruction.md").read_text()
    spec = make_spec(STACK, {"scope": "class"})
    family.materialize(spec, tmp_path / "c", built)
    assert "the class `BoundedStack`" in (tmp_path / "c/instruction.md").read_text()
    with pytest.raises(EnvloomError, match="one function"):
        family.materialize(make_spec(TEXT, {"scope": "function"}), tmp_path / "x", built)
    with pytest.raises(EnvloomError, match="one class"):
        family.materialize(make_spec(MATH, {"scope": "class"}), tmp_path / "x", built)
    mixed = [u for u in units if u.locus and u.locus.file in (MATH, TEXT)]
    with pytest.raises(EnvloomError, match="modules"):
        scope_target(mixed, "module")


def test_verifier_scores_agent_tests(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    task = tmp_path / "t"
    family.materialize(make_spec(MATH), task, built)
    good = _grade(task, built, GOOD_TESTS)
    assert good.signals["gate_failed"] is None
    assert good.signals["tests_collected"] == 4
    assert good.reward == 1.0
    assert all(u.outcome == "solved" for u in good.units)

    weak = _grade(
        task,
        built,
        "from minilib.mathutil import is_prime\n\n\ndef test_one():\n    assert not is_prime(1)\n",
    )
    assert 0.0 < weak.reward < 1.0

    brittle = _grade(task, built, BRITTLE_TESTS)
    assert brittle.signals["gate_failed"] == "brittle"
    assert brittle.reward == 0.0
    assert brittle.signals["static_flags"] == ["inspect_source"]
    assert brittle.signals["reads_library_source"] is True

    failing = _grade(task, built, FAILING_TESTS)
    assert failing.signals["gate_failed"] == "clean_run"
    assert failing.reward == 0.0
    assert all(u.outcome == "unsolved" for u in failing.units)


def test_binary_mode_uses_threshold(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    ctx = with_config(built, {"default_mode": "binary"}, tmp_path / "s")
    task = tmp_path / "t"
    result = family.materialize(make_spec(MATH, {"pass_threshold": 0.5}), task, ctx)
    assert result.reward_modes == ["binary", "fraction"]
    weak = _grade(
        task,
        ctx,
        "from minilib.mathutil import is_prime\n\n\ndef test_one():\n    assert not is_prime(1)\n",
    )
    assert weak.reward == 0.0
    assert _grade(task, ctx, GOOD_TESTS).reward == 1.0
    assert json.loads((task / "tests/spec.json").read_text())["pass_threshold"] == 0.5


def test_leak_scan_catches_withheld_tests(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    from envloom.families.testwrite.gates import LeakScanGate

    task = tmp_path / "t"
    family.materialize(make_spec(MATH), task, built)
    gate = LeakScanGate()
    assert gate.check(task, built).passed
    path = task / "environment/overlay/tests/test_mathutil.py"
    path.write_text(path.read_text() + "\n\ndef test_is_prime_true(n):\n    pass\n")
    manifest_path = task / "environment/overlay.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["files"]:
        if entry["path"] == "tests/test_mathutil.py":
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    result = gate.check(task, built)
    assert not result.passed and "withheld test test_is_prime_true" in (result.details_ref or "")


def test_materialize_rejects_bad_specs(
    family: TestwriteFamily, built: FixtureContext, make_spec: MakeSpec, tmp_path: Path
) -> None:
    ctx = with_config(built, {"knobs": {"visibility": ["white_box"]}}, tmp_path / "s")
    with pytest.raises(EnvloomError, match="not enabled"):
        family.materialize(make_spec(MATH, {"visibility": "black_box"}), tmp_path / "t", ctx)
    ctx = with_config(built, {"max_units": 2}, tmp_path / "m")
    with pytest.raises(EnvloomError, match="units"):
        family.materialize(make_spec(MATH), tmp_path / "t", ctx)


def test_config_validates_output_dir() -> None:
    from envloom.families.testwrite import TestwriteConfig

    assert TestwriteConfig(output_dir="tests/gen/").output_dir == "tests/gen"
    for bad in ("../escape", "/abs", ""):
        with pytest.raises(ValueError):
            TestwriteConfig(output_dir=bad)


def test_composition_neighbors_describe(family: TestwriteFamily, make_spec: MakeSpec) -> None:
    assert isinstance(family.composition("fraction"), FractionRule)
    rule = family.composition("binary")
    assert isinstance(rule, ThresholdFractionRule)
    assert rule.predict([1.0, 1.0, 0.0, 0.0, 1.0], {"pass_threshold": 0.6}).mean == pytest.approx(
        1.0
    )
    assert rule.predict([1.0, 0.0], {"pass_threshold": 0.8}).mean == pytest.approx(0.0)
    assert rule.predict([0.5, 0.5], {}).mean == pytest.approx(0.25)
    with pytest.raises(ValueError):
        family.composition("vector")
    assert family.reward_modes() == ["fraction", "binary"]
    spec = make_spec(MATH, {"scope": "function"}, qualname="is_prime")
    moves = {n.move for n in family.neighbors(spec)}
    assert {"visibility:white_box->black_box", "scope:function->module", "hint_level:1->0"} <= moves
    assert any(m.startswith("drop:") for m in moves)
    assert "scope=function" in family.describe(spec)


def test_oracle_only_uses_relocatable_killing_tests() -> None:
    from envloom.families.testwrite.assets import is_relocatable

    tree = {
        "tests/test_plain.py": (b"def test_a():\n    assert 1\n", False),
        "tests/test_data.py": (b"from pathlib import Path\nD = Path(__file__).parent\n", False),
        "tests/test_rel.py": (b"from .util import helper\n", False),
    }
    assert is_relocatable(tree, "tests/test_plain.py::test_a")
    assert not is_relocatable(tree, "tests/test_data.py::test_b")
    assert not is_relocatable(tree, "tests/test_rel.py::test_c")
    assert not is_relocatable(tree, "tests/missing.py::test_d")
