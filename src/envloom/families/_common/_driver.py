"""Batch pytest driver executed *inside* a sandbox (stdlib only; envloom is not installed there).

Usage: ``python -I _driver.py jobs.json results.json`` from the repository root. Each job replaces
some files, runs a list of test node IDs (or paths) with pytest, records which passed and which
did not, then restores the files. Results are written as JSON in job order.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Puts the import roots (argv[1], JSON, relative to the working directory) on sys.path, then runs
# pytest. ``-o pythonpath=`` would be simpler but crashes pytest < 8 when the repository has no
# pytest ini section.
_PYTEST_BOOT = (
    "import json, os, sys\n"
    "import pytest\n"
    "sys.path[:0] = [os.path.abspath(p) for p in json.loads(sys.argv[1])]\n"
    "sys.exit(pytest.main(sys.argv[2:]))\n"
)


def pytest_env() -> dict[str, str]:
    """Environment for pytest subprocesses.

    ``python -I`` would ignore ``PYTHONHASHSEED`` and ``PYTHONDONTWRITEBYTECODE``; stale
    bytecode then hides same-size mutants. So runs use ``-B -s`` and a clean environment
    without inherited ``PYTHON*`` variables instead.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return env


def junit_outcomes(xml_path: Path) -> tuple[set[str], set[str], bool]:
    """Parse a pytest ``junit_family=xunit1`` report.

    Returns:
        ``(passed, failed, collection_errors)``: node IDs (skips count as passed) and whether
        any module failed to collect.
    """
    passed: set[str] = set()
    failed: set[str] = set()
    collection_errors = False
    root = ET.parse(xml_path).getroot()
    for case in root.iter("testcase"):
        file = case.get("file")
        name = case.get("name", "")
        bad = case.find("failure") is not None or case.find("error") is not None
        if not file:
            collection_errors = collection_errors or bad
            continue
        module = file[:-3].replace("/", ".") if file.endswith(".py") else file
        classname = case.get("classname", "")
        rest = classname[len(module) :].lstrip(".") if classname.startswith(module) else ""
        node = "::".join([file, *([p for p in rest.split(".") if p]), name])
        (failed if bad else passed).add(node)
    return passed, failed, collection_errors


def run_pytest(
    targets: list[str], pythonpath: str, timeout_s: float, extra: list[str] | None = None
) -> dict[str, Any]:
    """Run pytest on ``targets`` in the current directory and summarize the outcome."""
    fd, xml_name = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    xml_path = Path(xml_name)
    cmd = [
        sys.executable,
        "-B",
        "-s",
        "-c",
        _PYTEST_BOOT,
        json.dumps(str(pythonpath).split()),
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "junit_family=xunit1",
        "--junitxml",
        str(xml_path),
        *(extra or []),
        *targets,
    ]
    env = pytest_env()
    start = time.monotonic()
    result: dict[str, Any] = {"exit_code": None, "timed_out": False}
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=False
        )
        result["exit_code"] = proc.returncode
        result["output_tail"] = (proc.stdout + proc.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        result["timed_out"] = True
    result["duration_s"] = time.monotonic() - start
    passed: set[str] = set()
    failed: set[str] = set()
    errors = False
    if xml_path.exists() and xml_path.stat().st_size > 0:
        try:
            passed, failed, errors = junit_outcomes(xml_path)
        except ET.ParseError:
            errors = True
    xml_path.unlink(missing_ok=True)
    result.update(passed=sorted(passed), failed=sorted(failed), collection_errors=errors)
    return result


def run_job(job: dict[str, Any], pythonpath: str, timeout_s: float) -> dict[str, Any]:
    """Apply a job's file replacements, run its tests, and restore the files."""
    backups: dict[str, bytes | None] = {}
    for rel, content in sorted(job.get("files", {}).items()):
        path = Path(rel)
        backups[rel] = path.read_bytes() if path.exists() else None
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    try:
        result = run_pytest(list(job["tests"]), pythonpath, timeout_s)
    finally:
        for rel, old in backups.items():
            if old is None:
                Path(rel).unlink(missing_ok=True)
            else:
                Path(rel).write_bytes(old)
    passed = set(result["passed"])
    result["failed"] = sorted(t for t in job["tests"] if t not in passed)
    result["passed"] = sorted(t for t in job["tests"] if t in passed)
    result["id"] = job["id"]
    return result


def main(argv: list[str]) -> int:
    """Entry point: run every job of ``argv[1]`` and write results to ``argv[2]``."""
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    results = [run_job(job, spec["pythonpath"], float(spec["timeout_s"])) for job in spec["jobs"]]
    out = Path(argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
