"""Common validation gates run on every materialized task (``docs/11`` §1).

Each gate is deterministic and returns a :class:`~envloom.schemas.task.GateResult`; ordinary
failures never raise. ``details_ref`` carries a short human-readable explanation [DEFAULT].
The ``determinism`` and ``resources`` checks need two materializations or the oracle's timing and
are performed by :func:`envloom.materialize.pipeline.materialize_variant`.
"""

import re
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from envloom.families.base import Gate, GateContext
from envloom.gates.harness import read_task_metadata, run_task_verifier
from envloom.materialize.overlay import OVERLAY_DIR, agent_tree
from envloom.sandbox.base import EnvironmentSpec
from envloom.schemas.task import GateResult

__all__ = [
    "BuildGate",
    "LeakScanGate",
    "LicenseGate",
    "NopGate",
    "OracleGate",
    "common_gates",
]

#: File or directory names that must never appear in the agent's tree.
FORBIDDEN_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "units.json",
        "verify.py",
        "verifier_kit.py",
        "verifier_config.json",
        "solve.sh",
        "solve.py",
    }
)
FORBIDDEN_SUFFIXES = (".patch", ".diff", ".pyc", ".pyo", ".orig", ".rej")
#: Build-time files of ``environment/`` that never reach the agent's ``/app``.
BUILD_METADATA = frozenset({"Dockerfile", "overlay.json"})
#: Strings that reveal provenance or unit identity.
FORBIDDEN_PATTERNS = (
    re.compile(rb"\bu-[0-9a-f]{12}\b"),
    re.compile(rb"\bvs-[0-9a-f]{16}\b"),
    re.compile(rb"\bm-[0-9a-f]{12}\b"),
    re.compile(rb"envloom", re.IGNORECASE),
    re.compile(rb"\bmutant", re.IGNORECASE),
    re.compile(rb"\bmutation", re.IGNORECASE),
)


def _timed(name: str, fn: Callable[[], tuple[bool, str]]) -> GateResult:
    start = time.monotonic()
    try:
        passed, detail = fn()
    except Exception as exc:  # a gate must report, not raise
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    return GateResult(
        name=name,
        passed=passed,
        details_ref=detail[:500] or None,
        duration_s=time.monotonic() - start,
    )


class BuildGate:
    """Agent and verifier images build (``docs/11`` §1 ``build``)."""

    name = "build"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Build both images through the sandbox backend."""

        def run() -> tuple[bool, str]:
            for sub in ("environment", "tests"):
                ctx.sandbox.build(
                    EnvironmentSpec(
                        dockerfile=(task_dir / sub / "Dockerfile").read_text(encoding="utf-8"),
                        context_dir=task_dir / sub,
                    )
                )
            return True, ""

        return _timed(self.name, run)


class NopGate:
    """The unmodified task gets reward 0 and no infra error."""

    name = "nop"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the verifier on the untouched ``/app`` tree."""

        def run() -> tuple[bool, str]:
            res = run_task_verifier(task_dir, ctx)
            if res.output is None:
                return False, res.error or "no output"
            ok = res.output.reward == 0.0 and not res.output.infra_error and res.reward_txt == 0.0
            return ok, f"reward={res.output.reward} infra={res.output.infra_error_kind}"

        return _timed(self.name, run)


class OracleGate:
    """Applying the reference solution gives reward 1 with every unit solved."""

    name = "oracle"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run ``solution/solve.py`` and then the verifier."""

        def run() -> tuple[bool, str]:
            res = run_task_verifier(task_dir, ctx, oracle=True)
            if res.output is None:
                return False, res.error or "no output"
            out = res.output
            ok = (
                out.reward == 1.0
                and res.reward_txt == 1.0
                and not out.infra_error
                and all(u.outcome == "solved" for u in out.units)
                and out.regressions.count == 0
            )
            return ok, f"reward={out.reward} regressions={out.regressions.count}"

        return _timed(self.name, run)


def _agent_files(task_dir: Path) -> list[Path]:
    files = [task_dir / "instruction.md"]
    files += sorted(p for p in (task_dir / "environment").rglob("*") if p.is_file() or p.is_dir())
    return files


def _fix_blocks(task_dir: Path) -> list[tuple[str, str]]:
    """``(path, fixed text with context)`` of every hunk in solution patches."""
    blocks = []
    for patch in sorted((task_dir / "solution").glob("*.patch")):
        path = ""
        new: list[str] = []
        for line in patch.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.startswith("+++ "):
                path = line[4:].strip().removeprefix("b/")
            elif line.startswith("@@") or line.startswith("--- "):
                if new and path:
                    blocks.append((path, "".join(new)))
                new = []
            elif line.startswith((" ", "+")):
                new.append(line[1:])
        if new and path:
            blocks.append((path, "".join(new)))
    return blocks


class LeakScanGate:
    """The agent-visible tree holds no verifier files, patches, IDs or provenance strings."""

    name = "leak_scan"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Scan ``instruction.md`` and ``environment/`` (including binary files)."""

        def run() -> tuple[bool, str]:
            problems: list[str] = []
            app = task_dir / "environment" / OVERLAY_DIR
            repo_id = str(read_task_metadata(task_dir).get("repo_id", ""))
            clean_root = ctx.repo_dir(repo_id) if repo_id else None
            for path in _agent_files(task_dir):
                rel = path.relative_to(task_dir).as_posix()
                if path.name in FORBIDDEN_NAMES or path.suffix in FORBIDDEN_SUFFIXES:
                    problems.append(f"forbidden file {rel}")
                    continue
                if path.is_dir():
                    continue
                data = path.read_bytes()
                # Only strings the materializer introduced are leaks: text already present in the
                # same file of the clean onboarded repository (e.g. a library that mentions a
                # marker word) is not [DEFAULT].
                clean = b""
                if clean_root is not None and path.is_relative_to(app):
                    original = clean_root / path.relative_to(app)
                    clean = original.read_bytes() if original.is_file() else b""
                for pattern in FORBIDDEN_PATTERNS:
                    if path.name in BUILD_METADATA and pattern.pattern == rb"envloom":
                        # Image references (envloom-<sha> tags) live only in build metadata,
                        # which is never copied into the agent's /app.
                        continue
                    if len(pattern.findall(data)) > len(pattern.findall(clean)):
                        problems.append(f"{pattern.pattern!r} in {rel}")
            for file, block in _fix_blocks(task_dir):
                target = app / file
                if target.is_file() and block in target.read_text(encoding="utf-8"):
                    problems.append(f"fixed code already present in {file}")
            return not problems, "; ".join(problems)

        return _timed(self.name, run)


class LicenseGate:
    """License files recorded at onboarding are present in the agent's ``/app`` at start."""

    name = "license"

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Check ``RepoProfile.license.files`` exist under ``environment/app``."""

        def run() -> tuple[bool, str]:
            repo_id = str(read_task_metadata(task_dir).get("repo_id", ""))
            files = ctx.repo(repo_id).license.files
            tmp = Path(tempfile.mkdtemp(prefix="license-", dir=ctx.scratch_dir))
            try:
                app = agent_tree(task_dir, ctx, repo_id, tmp / "app")
                missing = [f for f in files if not (app / f).is_file()]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return not missing, ", ".join(f"missing {f}" for f in missing)

        return _timed(self.name, run)


def common_gates() -> Sequence[Gate]:
    """The common gates in execution order."""
    return [BuildGate(), LeakScanGate(), LicenseGate(), NopGate(), OracleGate()]
