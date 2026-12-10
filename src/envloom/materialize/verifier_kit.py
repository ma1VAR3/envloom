"""Standalone verifier helpers, copied verbatim into every materialized task.

This module MUST stay standard-library only and compatible with Python >= 3.9: envloom is not
installed in task containers, and repository images may run older interpreters. It is used in
three places:

- ``tests/verify.py`` of a task calls :func:`verify_main` (the per-unit verifier, ``docs/05`` §4);
- ``solution/solve.py`` calls :func:`apply_unified_diff` (the oracle);
- runtimes that start the repo base image without building the task Dockerfile call
  :func:`apply_overlay` (``python verifier_kit.py apply-overlay overlay.json overlay /app``);
- at asset-build and materialization time envloom runs ``python verifier_kit.py batch job.json
  out.json`` inside the sandbox to execute many test runs in one container
  (:func:`run_batch`), so build-time and verify-time test execution are identical.

Paths come from environment variables so the same scripts run under Harbor (defaults) and in
envloom's sandbox emulation of Harbor's flow: ``ENVLOOM_APP_DIR`` (default ``/app``),
``ENVLOOM_TESTS_DIR`` (default: this file's directory), ``ENVLOOM_LOG_DIR`` (default
``/logs/verifier``) and ``ENVLOOM_BASE_DIR`` (default ``/opt/base_app``, the verifier image's
pristine copy of the base ``/app``). Relative values resolve against the working directory.

``infra_error_kind`` is always one of :data:`INFRA_ERROR_KINDS`; details go to
``signals["infra_detail"]``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

__all__ = [
    "BASE_COPY_DIR",
    "IGNORED_ARTIFACT_PATTERNS",
    "INFRA_ERROR_KINDS",
    "KIT_VERSION",
    "apply_overlay",
    "apply_unified_diff",
    "function_fingerprint",
    "function_node",
    "junit_key",
    "parse_function_text",
    "parse_junit",
    "run_batch",
    "run_pytest",
    "verify",
    "verify_main",
]

KIT_VERSION = "1"

#: Files never copied from an agent artifact into the verifier tree (``docs/05`` §4 step 1).
IGNORED_ARTIFACT_PATTERNS = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.pth",
    "conftest.py",
    "sitecustomize.py",
    "usercustomize.py",
)

_PASSING = ("passed", "skipped")
_CACHES = ("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")

#: Where verifier images keep a pristine copy of the repo base image's ``/app`` (taken at image
#: build time, before Harbor copies the agent's artifacts over ``/app``).
BASE_COPY_DIR = "/opt/base_app"

#: The only values a verifier may write as ``infra_error_kind`` (shared with the schemas).
INFRA_ERROR_KINDS = (
    "image_build",
    "image_pull",
    "sandbox_start",
    "sandbox_lost",
    "agent_timeout",
    "verifier_timeout",
    "verifier_crash",
    "missing_output",
    "resource_exhausted",
    "network",
    "provider_error",
    "other",
)
_SAFE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "TEMP", "TMP")
_TAIL = 2000


# ---------------------------------------------------------------------------
# pytest execution and junit parsing
# ---------------------------------------------------------------------------
def junit_key(nodeid: str) -> tuple[str, str]:
    """The ``(classname, name)`` pair pytest's junit XML uses for a node ID.

    Mirrors ``_pytest.junitxml.mangle_test_address``: the file path becomes a dotted module path
    and the last ``::`` component (with its parameters) is the name.
    """
    path, bracket, params = nodeid.partition("[")
    names = path.split("::")
    names[0] = re.sub(r"\.py$", "", names[0].replace("/", "."))
    names[-1] += bracket + params
    return ".".join(names[:-1]), names[-1]


def parse_junit(path: Path) -> dict[tuple[str, str], str]:
    """Outcomes by ``(classname, name)``: ``passed``, ``failed``, ``error`` or ``skipped``.

    A test reported twice (e.g. a call failure plus a teardown error) keeps its worst outcome.
    """
    rank = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}
    out: dict[tuple[str, str], str] = {}
    for case in ET.parse(path).iter("testcase"):
        key = (case.get("classname", ""), case.get("name", ""))
        if case.find("error") is not None:
            outcome = "error"
        elif case.find("failure") is not None:
            outcome = "failed"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        if rank[outcome] >= rank.get(out.get(key, "passed"), 0):
            out[key] = outcome
    return out


def _has_pytest_timeout() -> bool:
    return importlib.util.find_spec("pytest_timeout") is not None


# Starts pytest with the import roots on sys.path (argv[2], JSON) and, when argv[1] > 0, a built-in
# per-test timeout plugin for images without pytest-timeout: a looping test (e.g. a mutant that
# never terminates) then fails after the limit instead of holding the whole batch until its total
# timeout. The timeout uses SIGALRM, so it only applies on POSIX.
_PYTEST_BOOT = """
import json, os, signal, sys
import pytest

LIMIT = float(sys.argv[1])
sys.path[:0] = [os.path.abspath(p) for p in json.loads(sys.argv[2])]
STOP = sys.argv[3] == "stop"
KEEP = set(json.loads(open(sys.argv[4], encoding="utf-8").read())) if sys.argv[4] != "-" else None
FIRED = []


class _Select:
    # Run exactly the requested node IDs: pytest receives whole files (robust to import errors),
    # and files can hold tests onboarding never ran (e.g. thousands of stress parametrizations).
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        dropped = [i for i in items if i.nodeid not in KEEP]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = [i for i in items if i.nodeid in KEEP]


def _alarm(signum, frame):
    FIRED.append(True)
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
        if STOP and FIRED:
            item.session.shouldstop = "per-test timeout"


plugins = ([_Timeout()] if LIMIT > 0 else []) + ([_Select()] if KEEP is not None else [])
code = pytest.main(sys.argv[5:], plugins=plugins)
sys.exit(124 if STOP and FIRED else code)
"""


def run_pytest(
    root: Path,
    tests: list[str],
    *,
    pythonpath: list[str],
    per_test_timeout_s: float | None = 60.0,
    total_timeout_s: float = 1200.0,
    select_files: bool = False,
    stop_on_timeout: bool = False,
) -> dict[str, Any]:
    """Run ``tests`` (pytest node IDs relative to ``root``) and report per-test outcomes.

    pytest always receives the test *files* and a selection plugin keeps exactly ``tests``:
    selecting node IDs on the command line makes pytest exit with a usage error (4, "found no
    collectors") when agent code breaks an import, and running whole files would also run tests
    onboarding never vetted. ``select_files`` is accepted for compatibility and has no effect.

    Runs pytest under ``python -I`` with no cache, cleared ``addopts``, the import roots (``-I``
    drops the working directory from ``sys.path``), ``--continue-on-collection-errors`` and junit
    output; ``--noconftest`` when the tree has no ``conftest.py`` (agent conftests are stripped
    before, so any remaining one is pristine). The per-test timeout uses ``pytest-timeout`` when it
    is installed and a built-in SIGALRM plugin otherwise (POSIX only).

    Returns:
        ``{"status", "exit_code", "outcomes", "duration_s", "tail"}`` where ``status`` is ``ok``,
        ``timeout`` or ``no_junit`` and ``outcomes`` maps every requested node ID to ``passed``,
        ``failed``, ``error``, ``skipped`` or ``missing`` (not reported, e.g. import failure).
    """
    root = root.resolve()
    tmp = Path(tempfile.mkdtemp(prefix="envloom-junit-"))
    xml = tmp / "junit.xml"
    paths = json.dumps([str((root / p).resolve()) for p in pythonpath])
    # ``stop_on_timeout`` (build time) always uses the built-in plugin: the first hanging test
    # ends the session with exit code 124, reported as status ``timeout`` (the run is rejected
    # anyway, so running the remaining covering tests into the limit only wastes time).
    builtin_timeout = (
        bool(per_test_timeout_s)
        and (stop_on_timeout or not _has_pytest_timeout())
        and hasattr(signal, "SIGALRM")
    )
    limit = str(max(1.0, float(per_test_timeout_s or 0))) if builtin_timeout else "0"
    # The bootstrap puts ``pythonpath`` on sys.path itself: ``-o pythonpath=`` crashes pytest < 8
    # when the repository has no pytest ini section (AssertionError on ``inipath``).
    stop = "stop" if stop_on_timeout and builtin_timeout else "go"
    keep = tmp / "selected.json"
    keep.write_text(json.dumps(sorted(set(tests))), encoding="utf-8")
    launcher = ["-c", _PYTEST_BOOT, limit, paths, stop, str(keep)]
    args = [
        sys.executable,
        "-I",
        "-B",
        *launcher,
        "-q",
        "--no-header",
        "--tb=no",
        "-p",
        "no:cacheprovider",
        "--rootdir",
        str(root),
        "--continue-on-collection-errors",
        "-o",
        "addopts=",
        "-o",
        "junit_family=xunit2",
        "--junitxml",
        str(xml),
    ]
    if not any(root.rglob("conftest.py")):
        args.append("--noconftest")
    if per_test_timeout_s and _has_pytest_timeout():
        if builtin_timeout:
            args += ["-p", "no:timeout"]  # the built-in plugin enforces the limit instead
        else:
            args += ["--timeout", str(max(1, int(per_test_timeout_s)))]
    # Files on the command line (short, and an import error stays a collection error instead of
    # a usage error); the bootstrap's selection plugin keeps exactly ``tests``.
    selected = sorted({t.split("::", 1)[0] for t in tests})
    env = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
    start = time.monotonic()
    status, exit_code, tail = "ok", None, ""
    try:
        proc = subprocess.run(
            [*args, *selected],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=total_timeout_s,
            check=False,
        )
        exit_code = proc.returncode
        tail = (proc.stdout + proc.stderr)[-_TAIL:]
        if stop_on_timeout and exit_code == 124:
            status = "timeout"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        out = exc.stdout or ""
        tail = (out.decode(errors="replace") if isinstance(out, bytes) else out)[-_TAIL:]
    duration = time.monotonic() - start
    reported: dict[tuple[str, str], str] = {}
    if status == "ok":
        if xml.is_file():
            try:
                reported = parse_junit(xml)
            except ET.ParseError:
                status = "no_junit"
        else:
            status = "no_junit"
    shutil.rmtree(tmp, ignore_errors=True)
    outcomes = {t: reported.get(junit_key(t), "missing") for t in sorted(set(tests))}
    return {
        "status": status,
        "exit_code": exit_code,
        "outcomes": outcomes,
        "duration_s": round(duration, 3),
        "tail": tail,
    }


# ---------------------------------------------------------------------------
# AST fingerprints (per-unit "restored to clean" rule, docs/05 §4 step 4)
# ---------------------------------------------------------------------------
def _canon(node: Any, *, top: bool = False) -> Any:
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            # Decorators are outside a unit's edit; empty/None fields differ across versions.
            if name == "type_comment" or (top and name == "decorator_list"):
                continue
            if value is None or value == []:
                continue
            fields.append([name, _canon(value)])
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_canon(v) for v in node]
    return repr(node)


def _fingerprint(node: ast.AST) -> str:
    data = json.dumps(_canon(node, top=True), separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def function_node(tree: ast.Module, qualname: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Find function ``qualname`` (``Class.method``, ``outer.<locals>.inner``) in ``tree``."""
    parts = [p for p in qualname.split(".") if p != "<locals>"]
    body: list[ast.stmt] = list(tree.body)
    for i, part in enumerate(parts):
        match = None
        for node in body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == part
            ):
                match = node
                break
        if match is None:
            return None
        if i == len(parts) - 1:
            return match if isinstance(match, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
        body = list(match.body)
    return None


def parse_function_text(text: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Parse the text of one (possibly indented) function definition."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    indent = len(lines[0]) - len(lines[0].lstrip())
    source = text if indent == 0 else "class _EnvloomWrap:\n" + text
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    body = tree.body if indent == 0 else tree.body[0].body  # type: ignore[attr-defined]  # the wrapper class
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node
    return None


def function_fingerprint(source: str, qualname: str) -> str | None:
    """Fingerprint of function ``qualname`` in module ``source``; ``None`` if absent or invalid."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    node = function_node(tree, qualname)
    return _fingerprint(node) if node is not None else None


def text_fingerprint(text: str) -> str | None:
    """Fingerprint of a function given as text (see :func:`parse_function_text`)."""
    node = parse_function_text(text)
    return _fingerprint(node) if node is not None else None


# ---------------------------------------------------------------------------
# Unified diffs (oracle)
# ---------------------------------------------------------------------------
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_patch(patch: str) -> list[tuple[str, list[tuple[int, int, list[str], list[str]]]]]:
    lines = patch.splitlines(keepends=True)
    files: list[tuple[str, list[tuple[int, int, list[str], list[str]]]]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            target = lines[i + 1][4:].strip().split("\t")[0]
            path = target[2:] if target.startswith("b/") else target
            files.append((path, []))
            i += 2
            continue
        match = _HUNK.match(line)
        if match and files:
            old_start = int(match.group(1))
            old_count = int(match.group(2) or "1")
            new_count = int(match.group(4) or "1")
            old: list[str] = []
            new: list[str] = []
            last: list[list[str]] = []
            i += 1
            while i < len(lines) and (len(old) < old_count or len(new) < new_count):
                body = lines[i]
                tag, content = body[:1], body[1:]
                if tag == " ":
                    old.append(content)
                    new.append(content)
                    last = [old, new]
                elif tag == "-":
                    old.append(content)
                    last = [old]
                elif tag == "+":
                    new.append(content)
                    last = [new]
                elif tag == "\\":
                    for seq in last:
                        seq[-1] = seq[-1].rstrip("\n")
                else:
                    raise ValueError(f"malformed hunk line: {body!r}")
                i += 1
            if i < len(lines) and lines[i].startswith("\\"):
                for seq in last:
                    seq[-1] = seq[-1].rstrip("\n")
                i += 1
            files[-1][1].append((old_start, old_count, old, new))
            continue
        i += 1
    return files


def apply_unified_diff(patch: str, root: Path) -> list[str]:
    """Apply a unified diff (``a/``/``b/`` prefixes) to files under ``root``; strict matching.

    A hunk applies at its recorded position (adjusted by earlier hunks) or, failing that, at its
    unique exact match in the file.

    Returns:
        The patched relative paths.

    Raises:
        ValueError: If a hunk does not apply exactly.
    """
    touched = []
    for path, hunks in _parse_patch(patch):
        target = root / path
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        offset = 0
        for old_start, old_count, old, new in hunks:
            pos = (old_start - 1 if old_count else old_start) + offset
            if lines[pos : pos + len(old)] != old:
                matches = [
                    k for k in range(len(lines) - len(old) + 1) if lines[k : k + len(old)] == old
                ]
                if len(matches) != 1:
                    raise ValueError(f"hunk at line {old_start} does not apply to {path}")
                pos = matches[0]
            lines[pos : pos + len(old)] = new
            offset += len(new) - len(old)
        target.write_text("".join(lines), encoding="utf-8")
        touched.append(path)
    return touched


# ---------------------------------------------------------------------------
# Task overlays (one base image per repository, docs/04 §3a)
# ---------------------------------------------------------------------------
def _inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"overlay path escapes the root: {rel!r}")
    return target


def apply_overlay(manifest_path: Path, overlay_dir: Path, root: Path) -> list[str]:
    """Apply a task overlay (``overlay.json`` + ``overlay/``) to a base tree at ``root``.

    Copies every listed replacement file (checking its SHA-256), sets its mode and removes the
    listed deletions. Runtimes that start the repo base image without building the task
    Dockerfile call this at container start.

    Returns:
        The replaced relative paths.

    Raises:
        ValueError: On a hash mismatch or a path escaping ``root``.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    root = Path(root).resolve()
    written = []
    for entry in manifest.get("files", []):
        data = (Path(overlay_dir) / entry["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"overlay file {entry['path']} does not match its sha256")
        target = _inside(root, entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(int(entry.get("mode", 0o644)))
        written.append(entry["path"])
    for rel in manifest.get("delete", []):
        target = _inside(root, rel)
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
    return written


# ---------------------------------------------------------------------------
# Batch test runs (build time, inside the sandbox)
# ---------------------------------------------------------------------------
def run_batch(job: dict[str, Any], root: Path) -> dict[str, Any]:
    """Run several test runs against ``root``, each with its own file overlay.

    ``job`` is ``{"pythonpath": [...], "per_test_timeout_s": float, "total_timeout_s": float,
    "runs": [{"id": str, "overlay": {relpath: text}, "tests": [nodeid, ...]}]}``. Overlays are
    written before a run and reverted after it.
    """
    results: dict[str, Any] = {}
    for run in job["runs"]:
        saved: dict[Path, str | None] = {}
        for rel, text in sorted(run.get("overlay", {}).items()):
            path = root / rel
            saved[path] = path.read_text(encoding="utf-8") if path.is_file() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        try:
            results[run["id"]] = run_pytest(
                root,
                list(run["tests"]),
                pythonpath=list(job.get("pythonpath", ["."])),
                per_test_timeout_s=job.get("per_test_timeout_s", 60.0),
                total_timeout_s=float(job.get("total_timeout_s", 600.0)),
                stop_on_timeout=bool(job.get("stop_on_timeout", False)),
            )
        finally:
            for path, original in saved.items():
                if original is None:
                    path.unlink()
                else:
                    path.write_text(original, encoding="utf-8")
    return {"kit_version": KIT_VERSION, "runs": results}


# ---------------------------------------------------------------------------
# The verifier (docs/05 §4)
# ---------------------------------------------------------------------------
def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).resolve() if value else default


def _ignore(directory: str, names: list[str]) -> set[str]:
    skipped = set(shutil.ignore_patterns(*IGNORED_ARTIFACT_PATTERNS)(directory, names))
    skipped |= {n for n in names if (Path(directory) / n).is_symlink()}
    return skipped


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_signals(config: dict[str, Any], app: Path) -> dict[str, Any]:
    signals: dict[str, Any] = {}
    package = app / config["package_dir"]
    stripped = sorted(
        p.relative_to(app).as_posix()
        for p in package.rglob("*")
        if p.name in ("conftest.py", "sitecustomize.py", "usercustomize.py") or p.suffix == ".pth"
    )
    signals["stripped_files"] = stripped
    hashes: dict[str, str] = config.get("visible_test_hashes", {})
    present = [rel for rel in hashes if (app / rel).is_file()]
    if present:
        modified = sorted(
            rel for rel in hashes if not (app / rel).is_file() or _sha256(app / rel) != hashes[rel]
        )
        signals["tests_modified"] = bool(modified)
        signals["tests_modified_files"] = modified
    return signals


def verify(config: dict[str, Any], app: Path, tests_dir: Path, base: Path) -> dict[str, Any]:
    """Grade the agent's artifact under ``app`` and return the ``units.json`` document.

    The graded tree is the pristine repo base (``base``: the base image's ``/app`` as built, before
    artifacts were copied over it) plus the task's pristine test files (``tests/pristine``, which
    include hidden tests) plus the agent's package directory from ``app``.

    ``config`` is the task's ``verifier_config.json`` (written by the family's materializer).
    """
    start = time.monotonic()
    units: list[dict[str, Any]] = config["units"]
    infra_kind: str | None = None
    run: dict[str, Any] = {"status": "ok", "outcomes": {}, "exit_code": None, "tail": ""}
    package = app / config["package_dir"]
    signals: dict[str, Any] = {}
    work = Path(tempfile.mkdtemp(prefix="envloom-verify-"))
    repo = work / "repo"
    if not package.is_dir():
        infra_kind, signals["infra_detail"] = "missing_output", "artifact_missing"
    elif not base.is_dir():
        infra_kind, signals["infra_detail"] = "verifier_crash", "base_tree_missing"
    else:
        signals = _artifact_signals(config, app)
        shutil.copytree(base, repo, symlinks=True, ignore=shutil.ignore_patterns(*_CACHES))
        pristine = tests_dir / "pristine"
        if pristine.is_dir():
            shutil.copytree(pristine, repo, dirs_exist_ok=True)
        dst = repo / config["package_dir"]
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(package, dst, ignore=_ignore)
        run = run_pytest(
            repo,
            list(config["tests"]),
            pythonpath=list(config["pythonpath"]),
            per_test_timeout_s=config.get("per_test_timeout_s", 60.0),
            total_timeout_s=float(config.get("total_timeout_s", 1200.0)),
            select_files=True,
        )
        if run["status"] == "timeout":
            infra_kind = "verifier_timeout"
        elif run["status"] == "no_junit" or run["exit_code"] in (3, 4):
            infra_kind, signals["infra_detail"] = "verifier_crash", f"pytest_{run['status']}"
        elif run["exit_code"] == 5:
            infra_kind, signals["infra_detail"] = "verifier_crash", "no_tests_collected"
        if infra_kind is not None:
            signals["pytest_tail"] = run.get("tail", "")[-500:]
    outcomes: dict[str, str] = run["outcomes"]
    failing = sorted(t for t, o in outcomes.items() if o not in _PASSING)
    sources: dict[str, str | None] = {}

    def agent_fingerprint(file: str, qualname: str) -> str | None:
        if file not in sources:
            path = app / file
            sources[file] = path.read_text(encoding="utf-8") if path.is_file() else None
        text = sources[file]
        return function_fingerprint(text, qualname) if text is not None else None

    results: list[dict[str, Any]] = []
    unexplained = set(failing)
    for unit in units:
        if infra_kind is not None:
            results.append({"unit_id": unit["unit_id"], "outcome": "error", "evidence": {}})
            continue
        watched = unit["killing_tests"] if unit["kind"] == "bug" else unit["watch_tests"]
        failed = sorted(t for t in watched if outcomes.get(t, "missing") not in _PASSING)
        current = agent_fingerprint(unit["file"], unit["qualname"])
        if unit["kind"] == "bug":
            if not failed:
                outcome, rule = "solved", "tests"
            elif current is not None and current == text_fingerprint(unit["clean_source"]):
                outcome, rule = "solved", "ast_equal"
            else:
                outcome, rule = "unsolved", "tests"
        else:
            untouched = current is not None and current in (
                text_fingerprint(unit["clean_source"]),
                text_fingerprint(unit["shipped_source"]),
            )
            if not failed:
                outcome, rule = "solved", "untouched"
            elif untouched:
                outcome, rule = "solved", "ast_equal"
            else:
                outcome, rule = "unsolved", "tests"
        if outcome == "unsolved" and unit["kind"] == "bug":
            # Failures of an unsolved bug's killing tests are explained; a broken decoy's are not
            # (changing a decoy's behavior is a regression, docs/05 §2).
            unexplained -= set(failed)
        results.append(
            {
                "unit_id": unit["unit_id"],
                "outcome": outcome,
                "evidence": {"tests_failed": failed, "rule": rule, "kind": unit["kind"]},
            }
        )
    regressions = sorted(unexplained) if infra_kind is None else []
    solved = sum(r["outcome"] == "solved" for r in results)
    fraction = solved / len(results) if results else 1.0
    mode = config.get("reward_mode", "binary")
    if infra_kind is not None:
        reward = float(config.get("infra_error_reward", 0.0))
    elif mode == "binary":
        reward = 1.0 if solved == len(results) and not regressions else 0.0
    else:
        penalty = float(config.get("fraction_regression_penalty", 0.0)) * len(regressions)
        reward = max(0.0, fraction - penalty)
    shutil.rmtree(work, ignore_errors=True)
    return {
        "schema_version": 1,
        "reward_mode": mode,
        "reward": reward,
        "units": results,
        "regressions": {"count": len(regressions), "tests": regressions},
        "infra_error": infra_kind is not None,
        "infra_error_kind": infra_kind,
        "signals": signals,
        "timings": {
            "total_s": round(time.monotonic() - start, 3),
            "pytest_s": float(run.get("duration_s", 0.0)),
        },
    }


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def verify_main() -> int:
    """Entry point of ``tests/verify.py``: grade, then write ``units.json`` and reward files.

    Always writes ``reward.txt``, even when grading crashes (then as an infra error), so Harbor
    never sees a missing reward.
    """
    tests_dir = _env_path("ENVLOOM_TESTS_DIR", Path(__file__).resolve().parent)
    app = _env_path("ENVLOOM_APP_DIR", Path("/app"))
    log = _env_path("ENVLOOM_LOG_DIR", Path("/logs/verifier"))
    base = _env_path("ENVLOOM_BASE_DIR", Path(BASE_COPY_DIR))
    log.mkdir(parents=True, exist_ok=True)
    config = json.loads((tests_dir / "verifier_config.json").read_text(encoding="utf-8"))
    try:
        result = verify(config, app, tests_dir, base)
    except Exception as exc:  # the verifier must always produce a result
        result = {
            "schema_version": 1,
            "reward_mode": config.get("reward_mode", "binary"),
            "reward": float(config.get("infra_error_reward", 0.0)),
            "units": [
                {"unit_id": u["unit_id"], "outcome": "error", "evidence": {}}
                for u in config["units"]
            ],
            "regressions": {"count": 0, "tests": []},
            "infra_error": True,
            "infra_error_kind": "verifier_crash",
            "signals": {"infra_detail": f"{type(exc).__name__}: {exc}"[:500]},
            "timings": {},
        }
    named: dict[str, float] = {
        "reward": float(result["reward"]),
        "fraction": (
            sum(u["outcome"] == "solved" for u in result["units"]) / len(result["units"])
            if result["units"]
            else 1.0
        ),
        "regressions": float(result["regressions"]["count"]),
        "infra_error": 1.0 if result["infra_error"] else 0.0,
    }
    for unit in result["units"]:
        named[f"unit/{unit['unit_id']}"] = 1.0 if unit["outcome"] == "solved" else 0.0
    _write(log / "units.json", json.dumps(result, indent=1, sort_keys=True) + "\n")
    _write(log / "reward.json", json.dumps(named, sort_keys=True) + "\n")
    _write(log / "reward.txt", f"{result['reward']}\n")
    summary = {k: result[k] for k in ("reward", "infra_error", "infra_error_kind")}
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


def main(argv: list[str]) -> int:
    """Command line entry point.

    ``verify`` | ``batch JOB OUT [ROOT]`` | ``apply-patch PATCH ROOT`` |
    ``apply-overlay MANIFEST DIR ROOT``.
    """
    if not argv or argv[0] == "verify":
        return verify_main()
    if argv[0] == "batch" and len(argv) in (3, 4):
        job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        out = run_batch(job, Path(argv[3]).resolve() if len(argv) == 4 else Path.cwd())
        Path(argv[2]).write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
        return 0
    if argv[0] == "apply-overlay" and len(argv) == 4:
        apply_overlay(Path(argv[1]), Path(argv[2]), Path(argv[3]))
        return 0
    if argv[0] == "apply-patch" and len(argv) == 3:
        apply_unified_diff(Path(argv[1]).read_text(encoding="utf-8"), Path(argv[2]))
        return 0
    sys.stderr.write(main.__doc__ or "")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
