"""Verifier of ``testwrite`` tasks (``docs/18`` §3), shipped as ``tests/verify.py``.

Runs in the separate, no-network verifier container (stdlib + pytest only). Steps:

1. The image is the repository base image minus the withheld tests; Harbor adds only the agent's
   test directory (the artifact), so agent edits to library code have no effect. ``conftest.py``,
   ``.pth`` and compiled files are scrubbed from that directory.
2. Clean run: every agent test must pass on the unmodified code, else reward 0
   (``gate_failed: clean_run``).
3. Brittleness: the tests must also pass on a semantics-preserving rewrite of the scope, else
   reward 0 (``gate_failed: brittle``). Static flags record tests that read library source.
4. Mutant runs: apply each held-out mutant and run the agent's tests; a failure or error kills
   it. A timeout kills it only if the clean run was fast, otherwise the unit is an ``error``.

Reward: ``fraction`` = killed / n; ``binary`` = 1 if that fraction reaches ``pass_threshold``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

#: Never copied from ``/app`` into the work tree (caches, VCS data, bytecode).
SKIP_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache"})
SKIP_SUFFIXES = frozenset({".pyc", ".pyo"})
#: Removed from the agent's test directory (they would run code at collection time).
SCRUB_NAMES = frozenset({"conftest.py", "sitecustomize.py", "usercustomize.py"})
SCRUB_SUFFIXES = frozenset({".pth", ".so", ".pyd"})

#: Static patterns suggesting tests depend on source text rather than behavior (signals only).
STATIC_FLAGS = {
    "inspect_source": re.compile(r"\binspect\.(getsource|getsourcelines|getfile|getmodule)\b"),
    "py_file_access": re.compile(r"""\.py['"]"""),
    "dunder_file": re.compile(r"__file__"),
    "code_objects": re.compile(r"__code__|\bco_code\b"),
    "hashing": re.compile(r"\bhashlib\b"),
    "linecache": re.compile(r"\blinecache\b"),
    "package_data": re.compile(r"importlib\.resources|pkgutil\.get_data"),
}


# Puts the import roots (argv[2], JSON, relative to the working directory) on sys.path and, when
# argv[1] > 0, enforces a per-test timeout with SIGALRM (images without pytest-timeout), then runs
# pytest. ``-o pythonpath=`` would be simpler but crashes pytest < 8 when the repository has no
# pytest ini section. Same bootstrap as envloom.materialize.verifier_kit.
_PYTEST_BOOT = """
import json, os, signal, sys
import pytest

LIMIT = float(sys.argv[1])
sys.path[:0] = [os.path.abspath(p) for p in json.loads(sys.argv[2])]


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


sys.exit(pytest.main(sys.argv[3:], plugins=[_Timeout()] if LIMIT > 0 else []))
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
    """Delete conftest/``.pth``/compiled files below ``path``; returns what was removed."""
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
        node = node or "<collection>"
        bad = case.find("failure") is not None or case.find("error") is not None
        (failed if bad else passed).add(node)
    return passed, failed


def run_pytest(
    work: Path, targets: list[str], spec: dict[str, Any], timeout_s: float, extra: list[str]
) -> dict[str, Any]:
    """Run pytest in ``work``; returns exit code, timeout flag, duration and outcomes."""
    fd, name = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    xml = Path(name)
    cmd = [
        sys.executable,
        "-B",
        "-s",
        "-c",
        _PYTEST_BOOT,
        _builtin_timeout(float(spec["per_test_timeout_s"])),
        json.dumps(str(spec["pythonpath"]).split()),
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "junit_family=xunit1",
        "--junitxml",
        str(xml),
        *extra,
    ]
    if importlib.util.find_spec("pytest_timeout") is not None:
        cmd += ["--timeout", str(int(spec["per_test_timeout_s"]))]
    env = pytest_env()
    out: dict[str, Any] = {"exit_code": None, "timed_out": False}
    start = time.monotonic()
    try:
        proc = subprocess.run(
            [*cmd, *targets],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out["exit_code"] = proc.returncode
    except subprocess.TimeoutExpired:
        out["timed_out"] = True
    out["duration_s"] = time.monotonic() - start
    passed: set[str] = set()
    failed: set[str] = set()
    if xml.exists() and xml.stat().st_size:
        with contextlib.suppress(ET.ParseError):
            passed, failed = junit_outcomes(xml, work)
    xml.unlink(missing_ok=True)
    out["passed"], out["failed"] = passed, failed
    return out


def run_is_green(run: dict[str, Any]) -> bool:
    """No failures, no timeout, and pytest exited with 0 (or 5: nothing collected)."""
    return not run["timed_out"] and not run["failed"] and run["exit_code"] in (0, 5)


def static_flags(test_dir: Path) -> list[str]:
    """Names of :data:`STATIC_FLAGS` found in the agent's Python files."""
    found: set[str] = set()
    for path in sorted(test_dir.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        found.update(name for name, rx in STATIC_FLAGS.items() if rx.search(text))
    return sorted(found)


def apply_mutant(source: str, unit: dict[str, Any]) -> str | None:
    """``source`` with the unit's lines replaced, or ``None`` if they do not match."""
    lines = source.splitlines(keepends=True)
    start, end = int(unit["line_start"]) - 1, int(unit["line_end"])
    if end > len(lines) or "".join(lines[start:end]) != unit["original"]:
        return None
    return "".join([*lines[:start], unit["replacement"], *lines[end:]])


def _with_files(work: Path, replacements: dict[str, str], fn: Any) -> Any:
    backups = {rel: (work / rel).read_bytes() for rel in replacements}
    try:
        for rel, text in replacements.items():
            (work / rel).write_text(text, encoding="utf-8")
        return fn()
    finally:
        for rel, data in backups.items():
            (work / rel).write_bytes(data)


def mutant_runs(
    base: Path, spec: dict[str, Any], clean_s: float, scratch: Path
) -> dict[str, dict[str, Any]]:
    """Run the agent's tests against every mutant (parallel, one tree copy per worker)."""
    units = spec["units"]
    timeout = max(float(spec["min_mutant_timeout_s"]), 10.0 * clean_s)
    fast = clean_s <= float(spec["fast_clean_run_s"])
    workers = max(1, min(int(spec["max_workers"]), os.cpu_count() or 1, len(units)))
    trees: queue.Queue[Path] = queue.Queue()
    for i in range(workers):
        copy = scratch / f"worker{i}"
        shutil.copytree(base, copy)
        trees.put(copy)

    def one(unit: dict[str, Any]) -> dict[str, Any]:
        work = trees.get()
        try:
            source = (work / unit["file"]).read_text(encoding="utf-8")
            mutated = apply_mutant(source, unit)
            if mutated is None:
                return {"outcome": "error", "evidence": {"rule": "mutant_kill", "reason": "apply"}}
            run = _with_files(
                work,
                {unit["file"]: mutated},
                lambda: run_pytest(work, [spec["output_dir"]], spec, timeout, ["-x"]),
            )
        finally:
            trees.put(work)
        evidence: dict[str, Any] = {"rule": "mutant_kill", "timeout": run["timed_out"]}
        if run["timed_out"]:
            outcome = "solved" if fast else "error"
        elif run["failed"] or run["exit_code"] in (1, 2):
            outcome = "solved"
            evidence["tests_failed"] = sorted(run["failed"])[:5]
        elif run["exit_code"] in (0, 5):
            outcome = "unsolved"
        else:
            outcome = "error"
        evidence["exit_code"] = run["exit_code"]
        return {"outcome": outcome, "evidence": evidence}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, units))
    return {u["unit_id"]: r for u, r in zip(units, results, strict=True)}


def verify(app: Path, tests: Path) -> dict[str, Any]:
    """Grade the agent's tests under ``app`` with the bundle at ``tests``."""
    start = time.monotonic()
    spec: dict[str, Any] = json.loads((tests / "spec.json").read_text(encoding="utf-8"))
    mode = spec["reward_mode"]
    out_rel = spec["output_dir"]
    timings: dict[str, float] = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # /app = base image fork minus withheld tests + the agent's test directory
            # (the artifact). Library code there is pristine: agent edits never reach it.
            base = Path(tmp) / "base"
            copy_tree(app, base)
            dst = base / out_rel
            if dst.is_file():
                dst.unlink()
            dst.mkdir(parents=True, exist_ok=True)
            scrubbed = scrub(dst)
            flags = static_flags(dst)
            total = float(spec["total_timeout_s"])
            clean = run_pytest(base, [out_rel], spec, total, [])
            timings["clean_s"] = round(clean["duration_s"], 3)
            collected = len(clean["passed"]) + len(clean["failed"])
            gate: str | None = None
            if not run_is_green(clean):
                gate = "clean_run"
            elif collected:
                rewrites = {
                    f: (tests / "rewrite" / f).read_text(encoding="utf-8")
                    for f in spec["rewrite_files"]
                }
                rewritten = _with_files(
                    base, rewrites, lambda: run_pytest(base, [out_rel], spec, total, [])
                )
                timings["rewrite_s"] = round(rewritten["duration_s"], 3)
                if not run_is_green(rewritten):
                    gate = "brittle"
            if gate is None and collected:
                t0 = time.monotonic()
                outcomes = mutant_runs(base, spec, clean["duration_s"], Path(tmp))
                timings["mutants_s"] = round(time.monotonic() - t0, 3)
            else:
                reason = gate or "no_tests"
                outcomes = {
                    u["unit_id"]: {
                        "outcome": "unsolved",
                        "evidence": {"rule": "mutant_kill", "reason": reason},
                    }
                    for u in spec["units"]
                }
        units = [{"unit_id": u["unit_id"], **outcomes[u["unit_id"]]} for u in spec["units"]]
        killed = sum(1 for u in units if u["outcome"] == "solved")
        fraction = killed / len(units) if units and gate is None else 0.0
        binary = 1.0 if units and gate is None and fraction >= spec["pass_threshold"] else 0.0
        timings["total_s"] = round(time.monotonic() - start, 3)
        return {
            "schema_version": 1,
            "reward_mode": mode,
            "reward": binary if mode == "binary" else fraction,
            "units": units,
            "regressions": {"count": 0, "tests": []},
            "infra_error": False,
            "infra_error_kind": None,
            "signals": {
                "gate_failed": gate,
                "scrubbed_files": scrubbed,
                "tests_collected": collected,
                "clean_failed": sorted(clean["failed"])[:10],
                "static_flags": flags,
                "reads_library_source": bool(flags),
                "pass_threshold": spec["pass_threshold"],
            },
            "timings": timings,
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


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_outputs(logs: Path, result: dict[str, Any]) -> None:
    """Write ``units.json``, ``reward.json`` and ``reward.txt``."""
    logs.mkdir(parents=True, exist_ok=True)
    units = result["units"]
    killed = sum(1 for u in units if u["outcome"] == "solved")
    gated = result["signals"].get("gate_failed") is not None
    named = {
        "reward": result["reward"],
        "fraction": 0.0 if gated or not units else killed / len(units),
        "infra_error": float(result["infra_error"]),
    }
    named.update({f"unit/{u['unit_id']}": float(u["outcome"] == "solved") for u in units})
    _atomic_write(logs / "units.json", json.dumps(result, indent=1, sort_keys=True) + "\n")
    _atomic_write(logs / "reward.json", json.dumps(named, sort_keys=True) + "\n")
    _atomic_write(logs / "reward.txt", repr(float(result["reward"])) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``--app``, ``--tests``, ``--logs``)."""
    parser = argparse.ArgumentParser(description="testwrite verifier")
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
