"""Verifier of ``reconstruct`` tasks (``docs/19`` §3), shipped as ``tests/verify.py``.

Runs in the separate, no-network verifier container (stdlib + pytest only; envloom is not
installed there). The image is the repository base image with the task's stubs applied; Harbor
then replaces the artifact (package) directories with the agent's. The verifier copies ``/app``,
scrubs conftest/``.pth``/compiled files from the artifacts, restores pristine test files (hidden
ones included), runs the suite with ``-o pythonpath=…`` and writes ``reward.txt``,
``reward.json`` and ``units.json`` (the contract in ``docs/04`` §3).

A unit is solved iff all its graded killing tests pass, or the agent's function is
AST-identical to the original. Regressions are failing tests not explained by an unsolved unit.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

#: Never copied from ``/app`` into the work tree (caches, VCS data, bytecode).
SKIP_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache"})
SKIP_SUFFIXES = frozenset({".pyc", ".pyo"})
#: Removed from the agent's artifacts (they would run code at import or collection time).
SCRUB_NAMES = frozenset({"conftest.py", "sitecustomize.py", "usercustomize.py"})
SCRUB_SUFFIXES = frozenset({".pth", ".so", ".pyd"})


# Puts the import roots (argv[2], JSON, relative to the working directory) on sys.path, when
# argv[1] > 0 enforces a per-test timeout with SIGALRM (images without pytest-timeout), keeps only
# the node IDs listed in the JSON file argv[3] ("-" keeps everything), then runs pytest.
# ``-o pythonpath=`` would be simpler but crashes pytest < 8 when the repository has no pytest ini
# section. Same bootstrap as envloom.materialize.verifier_kit.
_PYTEST_BOOT = """
import json, os, signal, sys
import pytest

LIMIT = float(sys.argv[1])
sys.path[:0] = [os.path.abspath(p) for p in json.loads(sys.argv[2])]
KEEP = set(json.loads(open(sys.argv[3], encoding="utf-8").read())) if sys.argv[3] != "-" else None


def _alarm(signum, frame):
    raise TimeoutError(f"per-test timeout of {LIMIT:g}s exceeded")


def _timed():
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, LIMIT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _Timeout:
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_setup(self, item):
        yield from _timed()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        yield from _timed()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_teardown(self, item):
        yield from _timed()


# Test files can hold tests onboarding never ran (thousands of stress parametrizations); only the
# known suite may execute.
class _Select:
    def pytest_collection_modifyitems(self, config, items):
        dropped = [i for i in items if i.nodeid not in KEEP]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = [i for i in items if i.nodeid in KEEP]


plugins = ([_Timeout()] if LIMIT > 0 else []) + ([_Select()] if KEEP is not None else [])
sys.exit(pytest.main(sys.argv[4:], plugins=plugins))
"""


def _builtin_timeout(per_test_timeout_s: float) -> str:
    """argv[1] of the bootstrap: the SIGALRM limit, or 0 when pytest-timeout handles it."""
    if importlib.util.find_spec("pytest_timeout") is not None or not hasattr(signal, "SIGALRM"):
        return "0"
    return str(max(1.0, float(per_test_timeout_s)))


def pytest_env() -> dict[str, str]:
    """Environment for pytest subprocesses.

    ``python -I`` would ignore ``PYTHONHASHSEED`` and ``PYTHONDONTWRITEBYTECODE``; stale
    bytecode then hides same-size mutants. So runs use ``-B -s`` and a clean environment
    without inherited ``PYTHON*`` variables instead.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return env


def copy_tree(src: Path, dst: Path) -> None:
    """Copy ``src`` without caches, VCS data or bytecode (symlinks are copied as links)."""

    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in SKIP_NAMES or Path(n).suffix in SKIP_SUFFIXES}

    shutil.copytree(src, dst, ignore=ignore, symlinks=True)


def scrub(path: Path) -> list[str]:
    """Delete conftest/``.pth``/compiled files below an artifact path; returns what was removed."""
    removed = []
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if (p.name in SCRUB_NAMES or p.suffix in SCRUB_SUFFIXES) and not p.is_dir():
                p.unlink()
                removed.append(p.name)
    return removed


def _node_id(case: ET.Element, root: Path | None) -> str | None:
    """Node ID of a junit ``testcase``.

    The module comes from ``classname`` (the longest dotted prefix that is a file under
    ``root``): for unittest-style tests, ``file`` names the module that *defines* the method
    (e.g. a shared base class in the package), not the test module (found on Python-Markdown).
    """
    classname = case.get("classname", "")
    name = case.get("name", "")
    parts = [p for p in classname.split(".") if p]
    if root is not None:
        for i in range(len(parts), 0, -1):
            module = "/".join(parts[:i]) + ".py"
            if (root / module).is_file():
                return "::".join([module, *parts[i:], name])
    file = case.get("file")
    if not file:
        return None
    module_dotted = file[:-3].replace("/", ".") if file.endswith(".py") else file
    rest = (
        classname[len(module_dotted) :].lstrip(".") if classname.startswith(module_dotted) else ""
    )
    return "::".join([file, *[p for p in rest.split(".") if p], name])


def junit_outcomes(xml_path: Path, root: Path | None = None) -> tuple[set[str], set[str]]:
    """Passed (including skipped) and failed node IDs of a ``junit_family=xunit1`` report."""
    passed: set[str] = set()
    failed: set[str] = set()
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        node = _node_id(case, root)
        if node is None:
            continue
        bad = case.find("failure") is not None or case.find("error") is not None
        (failed if bad else passed).add(node)
    return passed, failed


def run_pytest(
    work: Path, targets: list[str], spec: dict[str, Any], keep: list[str] | None = None
) -> dict[str, Any]:
    """Run pytest in ``work`` and return passed node IDs plus run metadata.

    ``keep`` restricts the run to exactly these node IDs; other collected tests are deselected.
    """
    xml = work.parent / "junit.xml"
    selection = "-"
    if keep is not None:
        sel = work.parent / "selected.json"
        sel.write_text(json.dumps(sorted(keep)), encoding="utf-8")
        selection = str(sel)
    cmd = [
        sys.executable,
        "-B",
        "-s",
        "-c",
        _PYTEST_BOOT,
        _builtin_timeout(float(spec["per_test_timeout_s"])),
        json.dumps(str(spec["pythonpath"]).split()),
        selection,
        "-q",
        "-p",
        "no:cacheprovider",
        # One uncollectable module (e.g. data from a git submodule that is not in the fork) must
        # not abort the run and turn every test into a regression.
        "--continue-on-collection-errors",
        "-o",
        "junit_family=xunit1",
        "--junitxml",
        str(xml),
    ]
    per_test = importlib.util.find_spec("pytest_timeout") is not None
    if per_test:
        cmd += ["--timeout", str(int(spec["per_test_timeout_s"]))]
    env = pytest_env()
    out: dict[str, Any] = {"exit_code": None, "timed_out": False, "per_test_timeout": per_test}
    try:
        proc = subprocess.run(
            [*cmd, *targets],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=float(spec["total_timeout_s"]),
            check=False,
        )
        out["exit_code"] = proc.returncode
    except subprocess.TimeoutExpired:
        out["timed_out"] = True
    passed: set[str] = set()
    if xml.exists() and xml.stat().st_size:
        try:
            passed, _ = junit_outcomes(xml, work)
        except ET.ParseError:
            passed = set()
    out["passed"] = passed
    return out


def function_dump(source: str | None, qualname: str) -> str | None:
    """``ast.dump`` of function ``qualname`` without its docstring, or ``None``."""
    if source is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    target = qualname.split(".")
    body: list[ast.stmt] = tree.body
    node: ast.stmt | None = None
    for i, name in enumerate(target):
        node = next(
            (
                n
                for n in body
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                and n.name == name
            ),
            None,
        )
        if node is None:
            return None
        if i < len(target) - 1:
            if not isinstance(node, ast.ClassDef):
                return None
            body = node.body
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return None
    stmts = list(node.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    return ast.dump(ast.Module(body=stmts, type_ignores=[]))


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def grade(
    spec: dict[str, Any], passed: set[str], app: Path, pristine: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """Per-unit outcomes and regressions from the set of passing tests."""
    failed = {t for t in spec["tests_all"] if t not in passed}
    units = []
    unexplained = set(failed)
    for u in spec["units"]:
        graded = list(u["graded_tests"])
        bad = sorted(t for t in graded if t in failed)
        if not bad:
            outcome, rule = "solved", "tests"
        elif (
            original := function_dump(_read(pristine / u["file"]), u["qualname"])
        ) is not None and (function_dump(_read(app / u["file"]), u["qualname"]) == original):
            outcome, rule = "solved", "ast_equal"
        else:
            outcome, rule = "unsolved", "tests"
        if outcome == "unsolved":
            unexplained -= set(u["killing_tests"])
        units.append(
            {
                "unit_id": u["unit_id"],
                "outcome": outcome,
                "evidence": {"rule": rule, "tests_failed": bad},
            }
        )
    return units, sorted(unexplained)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_outputs(logs: Path, result: dict[str, Any]) -> None:
    """Write ``units.json``, ``reward.json`` and ``reward.txt``."""
    logs.mkdir(parents=True, exist_ok=True)
    units = result["units"]
    solved = sum(1 for u in units if u["outcome"] == "solved")
    named = {
        "reward": result["reward"],
        "fraction": solved / len(units) if units else 0.0,
        "regressions": float(result["regressions"]["count"]),
        "infra_error": float(result["infra_error"]),
    }
    named.update({f"unit/{u['unit_id']}": float(u["outcome"] == "solved") for u in units})
    _atomic_write(logs / "units.json", json.dumps(result, indent=1, sort_keys=True) + "\n")
    _atomic_write(logs / "reward.json", json.dumps(named, sort_keys=True) + "\n")
    _atomic_write(logs / "reward.txt", repr(float(result["reward"])) + "\n")


def verify(app: Path, tests: Path) -> dict[str, Any]:
    """Grade the agent tree at ``app`` with the bundle at ``tests``; returns ``units.json``."""
    start = time.monotonic()
    spec: dict[str, Any] = json.loads((tests / "spec.json").read_text(encoding="utf-8"))
    mode = spec["reward_mode"]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            # /app = base image fork + task stubs + the agent's artifacts (Harbor replaces
            # artifact directories, so files there are the agent's).
            copy_tree(app, work)
            scrubbed = [n for pkg in spec["packages"] for n in scrub(work / pkg)]
            for rel in spec["suite_files"]:  # pristine tests, including hidden ones
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(tests / "suite" / rel, dst)
            # Only the suite files onboarding collected; other modules under the test roots
            # may not even import in this environment.
            run = run_pytest(work, list(spec["suite_files"]), spec, list(spec["tests_all"]))
            units, regressions = grade(spec, run["passed"], work, tests / "originals")
        solved = sum(1 for u in units if u["outcome"] == "solved")
        binary = 1.0 if solved == len(units) and not regressions else 0.0
        fraction = solved / len(units) if units else 0.0
        return {
            "schema_version": 1,
            "reward_mode": mode,
            "reward": binary if mode == "binary" else fraction,
            "units": units,
            "regressions": {"count": len(regressions), "tests": regressions},
            "infra_error": False,
            "infra_error_kind": None,
            "signals": {
                "scrubbed_files": scrubbed,
                "suite_exit_code": run["exit_code"],
                "suite_timeout": run["timed_out"],
                "per_test_timeout": run["per_test_timeout"],
            },
            "timings": {"total_s": round(time.monotonic() - start, 3)},
        }
    except Exception as exc:  # a verifier crash is an infrastructure error (D-18)
        return {
            "schema_version": 1,
            "reward_mode": mode,
            "reward": float(spec.get("infra_error_reward", 0.0)),
            "units": [
                {"unit_id": u["unit_id"], "outcome": "error", "evidence": {}} for u in spec["units"]
            ],
            "regressions": {"count": 0, "tests": []},
            "infra_error": True,
            "infra_error_kind": "verifier_crash",
            "signals": {"error": f"{type(exc).__name__}: {exc}"[:500]},
            "timings": {"total_s": round(time.monotonic() - start, 3)},
        }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``--app``, ``--tests``, ``--logs``)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default=os.environ.get("ENVLOOM_APP_DIR", "/app"))
    parser.add_argument(
        "--tests", default=os.environ.get("ENVLOOM_TESTS_DIR", str(Path(__file__).resolve().parent))
    )
    parser.add_argument("--logs", default=os.environ.get("ENVLOOM_LOG_DIR", "/logs/verifier"))
    args = parser.parse_args(argv)
    result = verify(Path(args.app).resolve(), Path(args.tests).resolve())
    write_outputs(Path(args.logs).resolve(), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
