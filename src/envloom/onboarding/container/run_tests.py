"""Run a repository's test suite inside the sandbox (``python .envloom/run_tests.py ...``).

Steps: optionally install the working tree in editable mode (offline, no build isolation; falls
back to ``PYTHONPATH``), run pytest with the envloom plugin (under coverage.py when asked), retry
once without the repository's ``addopts`` on a pytest usage error (e.g. a plugin flag whose plugin
is not installed), and export per-test coverage contexts to JSON. Everything is written under
``--out``.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _install(out: Path) -> bool:
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--no-build-isolation",
        "--no-index",
        "--disable-pip-version-check",
        "--quiet",
        "-e",
        ".",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
    except subprocess.TimeoutExpired:
        (out / "install.log").write_text("timeout", encoding="utf-8")
        return False
    (out / "install.log").write_text(proc.stdout[-20000:] + proc.stderr[-20000:], encoding="utf-8")
    return proc.returncode == 0


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--install", choices=["editable", "pythonpath"], default="editable")
    parser.add_argument("--import-root", default=".")
    parser.add_argument("--source-pkgs", default="")
    parser.add_argument("--per-test-timeout", type=float, default=0.0)
    parser.add_argument("--no-addopts", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    installed = args.install == "editable" and _install(out)

    env = dict(os.environ)
    path_entries = [str(HERE)]
    if not installed:
        path_entries.append(str(Path(args.import_root).resolve()))
    if env.get("PYTHONPATH"):
        path_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path_entries)
    env["ENVLOOM_RESULTS"] = str(out / "results.jsonl")
    env["ENVLOOM_COLLECTED"] = str(out / "collected.json")
    env["ENVLOOM_TEST_TIMEOUT"] = str(args.per_test_timeout)
    env.setdefault("PYTHONHASHSEED", "0")

    prefix = [sys.executable]
    if args.coverage:
        rc = out / "coveragerc"
        pkgs = [p for p in args.source_pkgs.split(",") if p]
        rc.write_text(
            "[run]\n"
            f"source_pkgs = {', '.join(pkgs)}\n"
            "relative_files = True\n"
            f"data_file = {out / '.coverage'}\n"
            "[json]\nshow_contexts = True\n",
            encoding="utf-8",
        )
        prefix += ["-m", "coverage", "run", f"--rcfile={rc}"]
    base = [
        "-m",
        "pytest",
        "-p",
        "envloom_pytest_plugin",
        "-p",
        "no:cacheprovider",
        "--rootdir=.",
        "-q",
        "--continue-on-collection-errors",
        "-W",
        "ignore::pytest.PytestUnknownMarkWarning",
    ]

    def run(no_addopts: bool) -> int:
        for name in ("results.jsonl", "collected.json"):
            (out / name).unlink(missing_ok=True)
        cmd = prefix + base + (["-o", "addopts="] if no_addopts else []) + args.paths
        with (out / "pytest.log").open("w", encoding="utf-8") as log:
            return subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode

    no_addopts = args.no_addopts
    code = run(no_addopts)
    if code in (3, 4) and not no_addopts:  # internal or usage error: drop repo addopts once
        no_addopts = True
        code = run(no_addopts)

    if args.coverage:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                f"--rcfile={out / 'coveragerc'}",
                "-o",
                str(out / "coverage.json"),
                "--quiet",
            ],
            env=env,
            capture_output=True,
            check=False,
            timeout=1800,
        )
    summary = {
        "exit_code": code,
        "installed": installed,
        "no_addopts": no_addopts,
        "wall_s": time.monotonic() - started,
    }
    (out / "run.json").write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
