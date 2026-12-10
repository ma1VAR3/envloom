"""Family gates of ``testwrite`` (``docs/18`` §5). Verifier runs go through ``ctx.sandbox``."""

import tempfile
import time
from pathlib import Path

from envloom.families._common.gating import (
    comparable,
    forbidden_paths,
    gate_result,
    load_task_spec,
    scan_tree_for,
)
from envloom.families._common.repo import node_file, node_function
from envloom.families.base import GateContext
from envloom.gates.harness import emulate_app, run_task_verifier
from envloom.materialize.layout import defined_tests
from envloom.schemas.task import GateResult

__all__ = [
    "BudgetGate",
    "DeterminismGate",
    "LeakScanGate",
    "NopGate",
    "OracleGate",
    "RewriteGate",
]


class OracleGate:
    """The withheld killing tests reach the threshold and kill every unit individually."""

    name = "testwrite.oracle"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the oracle tests."""
        start = time.monotonic()
        run = run_task_verifier(task_dir, ctx, oracle=True)
        out = run.output
        if out is None:
            return gate_result(self.name, False, start, run.error)
        spec = load_task_spec(task_dir)
        killed = sum(1 for u in out.units if u.outcome == "solved")
        fraction = killed / len(out.units) if out.units else 0.0
        ok = (
            not out.infra_error
            and out.signals.get("gate_failed") is None
            and fraction >= float(spec["pass_threshold"])
            and killed == len(out.units)
        )
        return gate_result(self.name, ok, start, f"oracle killed {killed}/{len(out.units)}")


class NopGate:
    """No tests: reward 0 and every unit unsolved."""

    name = "testwrite.nop"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the untouched agent tree."""
        start = time.monotonic()
        run = run_task_verifier(task_dir, ctx, oracle=False)
        out = run.output
        if out is None:
            return gate_result(self.name, False, start, run.error)
        ok = (
            not out.infra_error
            and out.reward == 0.0
            and all(u.outcome == "unsolved" for u in out.units)
        )
        return gate_result(self.name, ok, start, f"nop reward {out.reward}")


class DeterminismGate:
    """Repeated nop and oracle runs give identical ``units.json`` (timings excluded)."""

    name = "testwrite.determinism"

    def __init__(self, repeats: int = 2) -> None:
        self.repeats = repeats

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Repeat both runs and compare."""
        start = time.monotonic()
        for solution in (False, True):
            seen = []
            for _ in range(self.repeats):
                out = run_task_verifier(task_dir, ctx, oracle=solution).output
                if out is None:
                    return gate_result(self.name, False, start, "verifier produced no output")
                seen.append(comparable(out))
            if any(s != seen[0] for s in seen[1:]):
                kind = "oracle" if solution else "nop"
                return gate_result(self.name, False, start, f"{kind} runs differ")
        return gate_result(self.name, True, start)


class RewriteGate:
    """The oracle tests pass on the semantics-preserving rewrite (not ``brittle``)."""

    name = "testwrite.rewrite"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the oracle and check the brittleness gate did not fire."""
        start = time.monotonic()
        out = run_task_verifier(task_dir, ctx, oracle=True).output
        if out is None:
            return gate_result(self.name, False, start, "verifier produced no output")
        gate = out.signals.get("gate_failed")
        return gate_result(self.name, gate is None, start, f"gate_failed={gate}")


class BudgetGate:
    """The oracle verifier run uses at most half of the verifier timeout (2x margin)."""

    name = "testwrite.budget"

    def __init__(self, margin: float = 2.0) -> None:
        self.margin = margin

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Time an oracle verifier run."""
        start = time.monotonic()
        out = run_task_verifier(task_dir, ctx, oracle=True).output
        if out is None:
            return gate_result(self.name, False, start, "verifier produced no output")
        budget = float(load_task_spec(task_dir)["total_timeout_s"]) / self.margin
        used = out.timings.get("total_s", float("inf"))
        return gate_result(self.name, used <= budget, start, f"{used:.1f}s > {budget:.1f}s")


class LeakScanGate:
    """The agent's view holds no unit/mutant IDs, withheld tests, bytecode or VCS data.

    For black-box variants the scope's source must not be in the agent tree either.
    """

    name = "testwrite.leak_scan"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Scan the emulated agent ``/app``, ``environment/`` and ``instruction.md``."""
        start = time.monotonic()
        spec = load_task_spec(task_dir)
        needles = {f"unit id {u['unit_id']}": u["unit_id"] for u in spec["units"]}
        blackbox = "AS impl" in (task_dir / "environment" / "Dockerfile").read_text("utf-8")
        with tempfile.TemporaryDirectory(dir=ctx.scratch_dir) as tmp:
            app = emulate_app(task_dir, ctx, "environment", Path(tmp) / "app")
            problems = forbidden_paths(app, "app")
            problems += forbidden_paths(task_dir / "environment", "environment")
            problems += [f"app/{p}" for p in scan_tree_for(app, needles)]
            defined: dict[str, set[tuple[str, ...]]] = {}
            for nid in spec["withheld_tests"]:
                file, qual = node_file(nid), node_function(nid)
                path = app / file
                if file not in defined:
                    text = path.read_text("utf-8", errors="replace") if path.is_file() else ""
                    defined[file] = defined_tests(text)
                # Class-qualified: other classes may define a method with the same name.
                if qual in defined[file]:
                    problems.append(f"{file}: withheld test {'::'.join(qual)}")
            if blackbox:
                problems += [
                    f"black-box source {f}" for f in spec["rewrite_files"] if (app / f).exists()
                ]
        problems += [f"environment/{p}" for p in scan_tree_for(task_dir / "environment", needles)]
        instruction = (task_dir / "instruction.md").read_text("utf-8")
        problems += [f"instruction.md: {k}" for k, v in needles.items() if v in instruction]
        return gate_result(self.name, not problems, start, "; ".join(problems[:10]))
