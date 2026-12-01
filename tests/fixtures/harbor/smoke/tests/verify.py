#!/usr/bin/env python3
"""Smoke-test verifier (separate container, no network).

Copies only the agent's artifact (/app/calc) into a fresh tree next to pristine hidden tests, runs
pytest isolated, and writes reward.txt, reward.json and units.json to /logs/verifier.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ART = Path("/app/calc")
TESTS = Path("/tests")
LOG = Path("/logs/verifier")
STRIP = ("__pycache__", "*.pyc", "*.so", "*.pth", "conftest.py", "sitecustomize.py", "usercustomize.py")


def write(reward, units, regressions, infra_error, kind=None):
    LOG.mkdir(parents=True, exist_ok=True)
    out = {
        "schema_version": 1,
        "reward_mode": "binary",
        "reward": float(reward),
        "units": units,
        "regressions": {"count": len(regressions), "tests": regressions},
        "infra_error": infra_error,
        "infra_error_kind": kind,
    }
    (LOG / "units.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    named = {
        "reward": float(reward),
        "fraction": sum(u["outcome"] == "solved" for u in units) / max(len(units), 1),
        "regressions": len(regressions),
        "infra_error": int(infra_error),
    }
    named.update({f"unit/{u['unit_id']}": int(u["outcome"] == "solved") for u in units})
    (LOG / "reward.json").write_text(json.dumps(named, sort_keys=True))
    (LOG / "reward.txt").write_text(str(int(reward)))


def main():
    spec = json.loads((TESTS / "units_spec.json").read_text())["units"]
    if not ART.is_dir():
        write(0, [{"unit_id": u["unit_id"], "outcome": "unsolved"} for u in spec], [], False)
        return
    work = Path(tempfile.mkdtemp(prefix="verify-"))
    shutil.copytree(ART, work / "calc", ignore=shutil.ignore_patterns(*STRIP))
    shutil.copytree(TESTS / "hidden", work / "tests")
    junit = work / "junit.xml"
    cmd = [sys.executable, "-I", "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider",
           "-o", "pythonpath=.", "--rootdir", str(work), "--junitxml", str(junit), "tests"]
    try:
        subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        write(0, [], [], True, "verifier_timeout")
        return
    if not junit.exists():
        write(0, [], [], True, "missing_output")
        return
    failed, seen = set(), set()
    for case in ET.parse(junit).getroot().iter("testcase"):
        node = case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")
        seen.add(node)
        if case.find("failure") is not None or case.find("error") is not None:
            failed.add(node)
    units, explained = [], set()
    for u in spec:
        kills = set(u["killing_tests"])
        solved = kills <= seen and not (kills & failed)
        explained |= kills & failed
        units.append({"unit_id": u["unit_id"], "outcome": "solved" if solved else "unsolved"})
    regressions = sorted(failed - explained)
    reward = all(u["outcome"] == "solved" for u in units) and not regressions
    write(1 if reward else 0, units, regressions, False)


if __name__ == "__main__":
    main()
