"""Family gates of ``reconstruct`` (``docs/19`` §4): oracle, nop, determinism, observability, leaks.

Every verifier run goes through ``ctx.sandbox`` (:mod:`envloom.families._common.localrun`).
"""

import tempfile
import time
from pathlib import Path

import libcst as cst

from envloom.families._common import cst as cstx
from envloom.families._common.localrun import (
    comparable,
    emulate_container,
    forbidden_paths,
    gate_result,
    load_task_spec,
    run_task_verifier,
    scan_tree_for,
)
from envloom.families.base import GateContext
from envloom.schemas.task import GateResult

__all__ = [
    "DeterminismGate",
    "LeakScanGate",
    "NopGate",
    "ObservabilityGate",
    "OracleGate",
]


class OracleGate:
    """Restoring the original bodies yields reward 1 with every unit solved."""

    name = "reconstruct.oracle"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the oracle solution."""
        start = time.monotonic()
        run = run_task_verifier(task_dir, ctx, with_solution=True)
        out = run.output
        if out is None:
            return gate_result(self.name, False, start, run.error)
        ok = (
            not out.infra_error
            and out.reward == 1.0
            and out.regressions.count == 0
            and all(u.outcome == "solved" for u in out.units)
        )
        return gate_result(self.name, ok, start, f"oracle reward {out.reward}, {out.units}")


class NopGate:
    """Leaving the stubs in place yields reward 0 with every unit unsolved."""

    name = "reconstruct.nop"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the untouched agent tree."""
        start = time.monotonic()
        run = run_task_verifier(task_dir, ctx, with_solution=False)
        out = run.output
        if out is None:
            return gate_result(self.name, False, start, run.error)
        ok = (
            not out.infra_error
            and out.reward == 0.0
            and all(u.outcome == "unsolved" for u in out.units)
        )
        return gate_result(self.name, ok, start, f"nop reward {out.reward}, {out.units}")


class DeterminismGate:
    """Two runs each of nop and oracle produce identical ``units.json`` (timings excluded)."""

    name = "reconstruct.determinism"

    def __init__(self, repeats: int = 2) -> None:
        self.repeats = repeats

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Repeat the nop and oracle runs and compare."""
        start = time.monotonic()
        for solution in (False, True):
            seen = []
            for _ in range(self.repeats):
                out = run_task_verifier(task_dir, ctx, with_solution=solution).output
                if out is None:
                    return gate_result(self.name, False, start, "verifier produced no output")
                seen.append(comparable(out))
            if any(s != seen[0] for s in seen[1:]):
                kind = "oracle" if solution else "nop"
                return gate_result(self.name, False, start, f"{kind} runs differ")
        return gate_result(self.name, True, start)


class ObservabilityGate:
    """Restoring one unit's body alone makes that unit solved (``docs/19`` §4)."""

    name = "reconstruct.observability"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """For each unit: restore only its function from the pristine copy and grade."""
        start = time.monotonic()
        spec = load_task_spec(task_dir)
        pristine = task_dir / "tests" / "originals"
        for unit in spec["units"]:
            others = [u for u in spec["units"] if u["unit_id"] != unit["unit_id"]]
            run = run_task_verifier(
                task_dir,
                ctx,
                with_solution=True,
                edit_app=_Restub(pristine, others, task_dir),
            )
            out = run.output
            if out is None:
                return gate_result(self.name, False, start, run.error)
            outcome = {u.unit_id: u.outcome for u in out.units}
            if outcome.get(unit["unit_id"]) != "solved":
                return gate_result(
                    self.name, False, start, f"unit {unit['unit_id']} not observable alone"
                )
        return gate_result(self.name, True, start)


def _find_or_none(module: cst.Module, qualname: str) -> cst.FunctionDef | None:
    try:
        return cstx.find_function(module, qualname)
    except cstx.CstError:
        return None  # deleted (stub_style=delete)


def _replace_with(node: cst.FunctionDef | None) -> cstx.FunctionEdit:
    def edit(_: cst.FunctionDef) -> cst.FunctionDef | None:
        return node

    return edit


class _Restub:
    """Edit callback: in the solved tree, re-apply the variant's stubs to the given units."""

    def __init__(self, pristine: Path, others: list[dict[str, str]], task_dir: Path) -> None:
        self.pristine = pristine
        self.others = others
        self.task_dir = task_dir

    def __call__(self, app: Path) -> None:
        by_file: dict[str, list[str]] = {}
        for u in self.others:
            by_file.setdefault(u["file"], []).append(u["qualname"])
        for file, qualnames in sorted(by_file.items()):
            stubbed = (self.task_dir / "environment" / "overlay" / file).read_text("utf-8")
            original = (self.pristine / file).read_text("utf-8")
            module = cstx.parse(stubbed, file)
            edits = {q: _replace_with(_find_or_none(module, q)) for q in qualnames}
            new = cstx.rewrite_functions(original, edits, file)
            (app / file).write_text(new, encoding="utf-8")


class LeakScanGate:
    """No original body, unit ID, bytecode or VCS data anywhere in the agent's view."""

    name = "reconstruct.leak_scan"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Scan the emulated agent ``/app``, ``environment/`` and ``instruction.md``."""
        start = time.monotonic()
        spec = load_task_spec(task_dir)
        needles: dict[str, str] = {}
        originals = task_dir / "tests" / "originals"
        for u in spec["units"]:
            needles[f"unit id {u['unit_id']}"] = u["unit_id"]
            module = cstx.parse((originals / u["file"]).read_text("utf-8"), u["file"])
            body = cstx.normalize_code(cstx.body_text(cstx.find_function(module, u["qualname"])))
            needles[f"body of {u['qualname']}"] = body
        with tempfile.TemporaryDirectory(dir=ctx.scratch_dir) as tmp:
            view = emulate_container(task_dir, ctx, "environment", Path(tmp) / "app")
            problems = forbidden_paths(view, "app")
            problems += forbidden_paths(task_dir / "environment", "environment")
            problems += [
                f"app/{p}" for p in scan_tree_for(view, needles, normalize=cstx.normalize_code)
            ]
        problems += [
            f"environment/{p}"
            for p in scan_tree_for(task_dir / "environment", needles, normalize=cstx.normalize_code)
        ]
        instruction = cstx.normalize_code((task_dir / "instruction.md").read_text("utf-8"))
        problems += [f"instruction.md: {k}" for k, v in sorted(needles.items()) if v in instruction]
        return gate_result(self.name, not problems, start, "; ".join(problems[:10]))
