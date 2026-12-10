"""Batched pytest runs inside a sandbox, shared by asset builds and materialization.

One sandbox call executes many test runs (each with its own file overlay) through the task
verifier kit (:func:`envloom.materialize.verifier_kit.run_batch`), so build-time test execution
uses exactly the same pytest invocation as the task verifier, and container start-up is paid once
per batch rather than once per mutant.
"""

import json
import shutil
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import Field

from envloom.materialize import verifier_kit
from envloom.sandbox.base import ExecRequest, ImageRef, SandboxBackend
from envloom.schemas._base import Record

__all__ = [
    "RunOutcome",
    "TestOutcome",
    "TestRun",
    "copy_repo",
    "derived_test_timeout",
    "run_test_batch",
]

TestOutcome = Literal["passed", "failed", "error", "skipped", "missing"]

#: Never copied into sandboxes or tasks (caches and VCS metadata).
REPO_IGNORE = (".git", "__pycache__", "*.pyc", "*.pyo", ".pytest_cache", "*.egg-info", ".DS_Store")


@dataclass(frozen=True, slots=True)
class TestRun:
    """One test run: overlay these files on the repository, then run ``tests``."""

    __test__ = False  # not a pytest test class

    run_id: str
    tests: Sequence[str]
    overlay: dict[str, str] = field(default_factory=dict)


class RunOutcome(Record):
    """Outcome of one :class:`TestRun`."""

    status: Literal["ok", "timeout", "no_junit", "infra"]
    exit_code: int | None = None
    outcomes: dict[str, TestOutcome] = Field(default_factory=dict)
    duration_s: float = 0.0
    tail: str = ""

    def failing(self) -> list[str]:
        """Sorted node IDs that did not pass (``missing`` counts as failing)."""
        return sorted(t for t, o in self.outcomes.items() if o not in ("passed", "skipped"))

    @property
    def import_failure(self) -> bool:
        """Whether some requested test was never reported (collection or import error)."""
        return any(o == "missing" for o in self.outcomes.values())


def derived_test_timeout(
    clean_suite_s: float, cap_s: float, *, factor: float = 5.0, minimum_s: float = 10.0
) -> float:
    """Build-time per-test timeout from a clean run of the covering tests [DEFAULT].

    The clean run bounds every single clean test, so a test that needs ``factor`` times as long
    under a modification is (almost surely) a hang. Capped at the verifier's per-test timeout.
    """
    return min(float(cap_s), max(float(minimum_s), factor * clean_suite_s))


def copy_repo(src: Path, dst: Path) -> Path:
    """Copy a repository tree without caches or VCS metadata; the copy is owner-writable.

    Sources are often read-only working-set copies from Storage (``docs/17`` §2.1); copies are
    meant to be edited, so the owner write bit is added to every copied file and directory.
    """
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*REPO_IGNORE), symlinks=True)
    for path in (dst, *dst.rglob("*")):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    return dst


def run_test_batch(
    sandbox: SandboxBackend,
    image: ImageRef,
    repo_dir: Path,
    runs: Sequence[TestRun],
    *,
    pythonpath: Sequence[str],
    scratch: Path,
    per_test_timeout_s: float = 60.0,
    total_timeout_s: float = 600.0,
    cpus: int = 2,
    memory_mb: int = 4096,
) -> dict[str, RunOutcome]:
    """Execute ``runs`` against a copy of ``repo_dir`` in one sandbox call.

    Args:
        sandbox: Backend that runs the repository code.
        image: Image with the repository's Python environment (pytest installed).
        repo_dir: Repository tree (not modified).
        runs: Test runs with unique ``run_id``.
        pythonpath: Directories (relative to the repository root) for ``-o pythonpath``.
        scratch: Local directory for temporary files.
        per_test_timeout_s: Per-test timeout (when ``pytest-timeout`` is available).
        total_timeout_s: Timeout of each pytest invocation.
        cpus: CPU limit of the container.
        memory_mb: Memory limit of the container.

    Returns:
        Outcomes by ``run_id``. If the sandbox call itself fails, every run has status
        ``infra``.
    """
    if not runs:
        return {}
    ids = [r.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("run ids must be unique")
    work = Path(tempfile.mkdtemp(prefix="testrun-", dir=scratch))
    try:
        copy_repo(repo_dir, work / "repo")
        kit = work / "_kit"
        kit.mkdir()
        shutil.copyfile(Path(verifier_kit.__file__), kit / "verifier_kit.py")
        job = {
            "pythonpath": list(pythonpath),
            "per_test_timeout_s": per_test_timeout_s,
            "total_timeout_s": total_timeout_s,
            # Build runs: a hanging test rejects the candidate, so stop at the first one.
            "stop_on_timeout": True,
            "runs": [
                {
                    "id": r.run_id,
                    "overlay": dict(sorted(r.overlay.items())),
                    "tests": sorted(r.tests),
                }
                for r in runs
            ],
        }
        (kit / "job.json").write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
        out_dir = work / "_out"
        out_dir.mkdir()
        result = sandbox.exec(
            ExecRequest(
                image=image,
                command=[
                    "python",
                    "-I",
                    "_kit/verifier_kit.py",
                    "batch",
                    "_kit/job.json",
                    "_kit/out.json",
                    "repo",
                ],
                workdir=work,
                collect=["_kit/out.json"],
                out_dir=out_dir,
                timeout_s=total_timeout_s * len(runs) + 120.0,
                cpus=cpus,
                memory_mb=memory_mb,
            )
        )
        out_file = out_dir / "_kit" / "out.json"
        if result.exit_code != 0 or not out_file.is_file():
            tail = (result.stdout + result.stderr)[-2000:]
            detail = (
                f"exit={result.exit_code} infra={result.infra_error} {result.infra_detail}"
            )
            return {i: RunOutcome(status="infra", tail=f"{detail}\n{tail}") for i in ids}
        data = json.loads(out_file.read_text(encoding="utf-8"))["runs"]
        return {i: RunOutcome.model_validate(data[i]) for i in ids}
    finally:
        shutil.rmtree(work, ignore_errors=True)
