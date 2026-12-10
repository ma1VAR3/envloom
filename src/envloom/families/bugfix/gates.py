"""Bugfix-specific gates (``docs/05`` §5), run in addition to the common gates.

- ``unit_nop``: under the nop agent every bug unit is unsolved and every decoy solved;
- ``partial_oracle``: fixing all bug units but one (chosen with the derived RNG) leaves exactly
  that unit unsolved and the binary reward at 0;
- ``bugfix_leak``: hidden test functions and the clean text of regressed lines do not appear in
  the agent's tree.

Per-unit observability inside the combined variant is enforced at materialization time (masked
units are dropped), and the verifier's determinism by the pipeline's ``determinism`` gate.
"""

import json
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from envloom.families.base import GateContext
from envloom.gates.harness import read_task_metadata, run_task_verifier
from envloom.materialize.layout import defined_tests, nodeid_key
from envloom.materialize.overlay import agent_tree
from envloom.schemas.task import GateResult

__all__ = ["BugfixLeakGate", "PartialOracleGate", "UnitNopGate"]


def _config(task_dir: Path) -> dict[str, Any]:
    data = json.loads((task_dir / "tests" / "verifier_config.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _result(name: str, fn: Callable[[], tuple[bool, str]]) -> GateResult:
    start = time.monotonic()
    try:
        passed, detail = fn()
    except Exception as exc:  # gates report, never raise
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    return GateResult(
        name=name,
        passed=passed,
        details_ref=detail[:500] or None,
        duration_s=time.monotonic() - start,
    )


class UnitNopGate:
    """Nop: bug units unsolved, decoys solved."""

    name = "unit_nop"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the untouched task and check per-unit outcomes."""

        def run() -> tuple[bool, str]:
            kinds = {u["unit_id"]: u["kind"] for u in _config(task_dir)["units"]}
            res = run_task_verifier(task_dir, ctx)
            if res.output is None:
                return False, res.error or "no output"
            wrong = [
                u.unit_id
                for u in res.output.units
                if u.outcome != ("unsolved" if kinds.get(u.unit_id) == "bug" else "solved")
            ]
            return not wrong, ", ".join(f"unexpected outcome for {w}" for w in wrong)

        return _result(self.name, run)


class PartialOracleGate:
    """All fixes but one: exactly that unit is unsolved."""

    name = "partial_oracle"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Restore every bug unit's clean function except one and verify."""

        def run() -> tuple[bool, str]:
            config = _config(task_dir)
            bugs = [u for u in config["units"] if u["kind"] == "bug"]
            if len(bugs) < 2:
                return True, "single unit: covered by oracle/nop"
            variant = str(read_task_metadata(task_dir).get("variant_id", "unknown"))
            rng = ctx.rng("gates", variant, "partial_oracle")
            left_out = bugs[int(rng.integers(len(bugs)))]

            def fix_others(app: Path) -> None:
                for unit in bugs:
                    if unit is left_out:
                        continue
                    path = app / unit["file"]
                    text = path.read_text(encoding="utf-8")
                    if text.count(unit["shipped_source"]) != 1:
                        raise ValueError(f"cannot locate {unit['qualname']} in {unit['file']}")
                    path.write_text(text.replace(unit["shipped_source"], unit["clean_source"]))

            res = run_task_verifier(task_dir, ctx, modify_app=fix_others)
            if res.output is None:
                return False, res.error or "no output"
            unsolved = sorted(u.unit_id for u in res.output.units if u.outcome != "solved")
            ok = unsolved == [left_out["unit_id"]] and not res.output.infra_error
            if config.get("reward_mode") == "binary":
                ok = ok and res.output.reward == 0.0
            return ok, f"left out {left_out['unit_id']}, unsolved {unsolved}"

        return _result(self.name, run)


class BugfixLeakGate:
    """Hidden tests and clean code of regressed lines are absent from the agent tree."""

    name = "bugfix_leak"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Scan the agent tree for hidden test definitions and restored code."""

        def run() -> tuple[bool, str]:
            config = _config(task_dir)
            repo_id = str(read_task_metadata(task_dir).get("repo_id", ""))
            tmp = Path(tempfile.mkdtemp(prefix="bugfix-leak-", dir=ctx.scratch_dir))
            try:
                app = agent_tree(task_dir, ctx, repo_id, tmp / "app")
                texts = {
                    p.relative_to(app).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                    for p in sorted(app.rglob("*.py"))
                }
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            problems: list[str] = []
            shipped = set(config.get("shipped_tests", []))
            shipped_keys = {(n.split("::", 1)[0], nodeid_key(n)) for n in shipped}
            defined: dict[str, set[tuple[str, ...]]] = {}
            for test in sorted(set(config["tests"]) - shipped):
                file, key = test.split("::", 1)[0], nodeid_key(test)
                if not key or (file, key) in shipped_keys or file not in texts:
                    continue
                if file not in defined:
                    defined[file] = defined_tests(texts[file])
                if key in defined[file]:
                    problems.append(f"hidden test {test} shipped")
            for unit in config["units"]:
                if unit["kind"] != "bug":
                    continue
                text = texts.get(unit["file"], "")
                if unit["clean_source"] in text:
                    problems.append(f"clean code of {unit['qualname']} present")
                if unit["shipped_source"] not in text:
                    problems.append(f"regressed code of {unit['qualname']} missing")
            return not problems, "; ".join(problems)

        return _result(self.name, run)
