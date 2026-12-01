"""Run batches of pytest jobs on modified copies of a repository through ``ctx.sandbox``.

Used at asset-build time to find killing tests (stubbed functions, mutants) and to validate
semantics-preserving rewrites. Repository code only ever runs inside the sandbox.
"""

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from envloom.families._common.repo import Tree
from envloom.families.base import BuildContext
from envloom.sandbox.base import ExecRequest

__all__ = ["PytestJob", "PytestJobResult", "run_pytest_jobs"]

_RUN_DIR = ".envloom_run"


@dataclass(frozen=True, slots=True)
class PytestJob:
    """Replace ``files`` (text, or ``None`` to delete) and run ``tests`` (node IDs)."""

    job_id: str
    tests: tuple[str, ...]
    files: Mapping[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PytestJobResult:
    """Outcome of one :class:`PytestJob`. ``ok`` is false if the run itself broke."""

    job_id: str
    passed: frozenset[str]
    failed: tuple[str, ...]
    exit_code: int | None
    timed_out: bool
    collection_errors: bool
    duration_s: float

    @property
    def ok(self) -> bool:
        """The run completed and produced a parseable report."""
        return not self.timed_out and self.exit_code in (0, 1)


def _write_tree(tree: Tree, root: Path) -> None:
    for rel, (data, _) in sorted(tree.items()):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)


def run_pytest_jobs(
    ctx: BuildContext,
    repo_id: str,
    tree: Tree,
    jobs: Sequence[PytestJob],
    *,
    pythonpath: Sequence[str],
    timeout_s: float,
    batch_size: int = 50,
    cpus: int = 2,
    memory_mb: int = 4096,
) -> dict[str, PytestJobResult]:
    """Run ``jobs`` against ``tree`` in the repository image, ``batch_size`` jobs per container.

    A batch whose container fails, times out or reports an infrastructure error yields results
    with ``exit_code=None`` for each of its jobs; callers treat them as rejections.
    """
    driver = files("envloom.families._common").joinpath("_driver.py").read_text(encoding="utf-8")
    image = ctx.repo_image(repo_id)
    results: dict[str, PytestJobResult] = {}
    for start in range(0, len(jobs), batch_size):
        batch = list(jobs[start : start + batch_size])
        with tempfile.TemporaryDirectory(dir=ctx.scratch_dir) as tmp:
            work = Path(tmp) / "work"
            out = Path(tmp) / "out"
            _write_tree(tree, work)
            run = work / _RUN_DIR
            run.mkdir(parents=True, exist_ok=True)
            (run / "driver.py").write_text(driver, encoding="utf-8")
            payload = {
                "pythonpath": " ".join(pythonpath),
                "timeout_s": timeout_s,
                "jobs": [
                    {"id": j.job_id, "tests": list(j.tests), "files": dict(j.files)} for j in batch
                ],
            }
            (run / "jobs.json").write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            res = ctx.sandbox.exec(
                ExecRequest(
                    image=image,
                    command=[
                        "python",
                        "-I",
                        f"{_RUN_DIR}/driver.py",
                        f"{_RUN_DIR}/jobs.json",
                        f"{_RUN_DIR}/results.json",
                    ],
                    workdir=work,
                    collect=[f"{_RUN_DIR}/results.json"],
                    out_dir=out,
                    timeout_s=timeout_s * len(batch) + 120.0,
                    cpus=cpus,
                    memory_mb=memory_mb,
                )
            )
            result_file = out / _RUN_DIR / "results.json"
            if res.infra_error or res.timed_out or not result_file.exists():
                ctx.logger.warning(
                    "pytest batch failed (infra=%s, timed_out=%s, exit=%s): %s",
                    res.infra_error,
                    res.timed_out,
                    res.exit_code,
                    res.stderr[-500:],
                )
                for j in batch:
                    results[j.job_id] = PytestJobResult(
                        j.job_id, frozenset(), j.tests, None, res.timed_out, False, 0.0
                    )
                continue
            for raw in json.loads(result_file.read_text(encoding="utf-8")):
                results[raw["id"]] = PytestJobResult(
                    job_id=raw["id"],
                    passed=frozenset(raw["passed"]),
                    failed=tuple(raw["failed"]),
                    exit_code=raw["exit_code"],
                    timed_out=bool(raw["timed_out"]),
                    collection_errors=bool(raw["collection_errors"]),
                    duration_s=float(raw["duration_s"]),
                )
    return results
