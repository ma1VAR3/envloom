"""Run batches of pytest jobs on modified copies of a repository through ``ctx.sandbox``.

Used at asset-build time to find killing tests (stubbed functions, mutants) and to validate
semantics-preserving rewrites. A thin adapter over the family-agnostic
:func:`envloom.materialize.testrun.run_test_batch` (the verifier kit's batch mode), so every family
shares one runner: per-test timeouts without ``pytest-timeout``, import roots set without
``-o pythonpath``, junit parsing. Repository code only ever runs inside the sandbox.
"""

import math
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from envloom.families._common.repo import Tree
from envloom.families.base import BuildContext
from envloom.materialize.testrun import RunOutcome, TestRun, derived_test_timeout, run_test_batch

__all__ = ["PytestJob", "PytestJobResult", "run_jobs_after_baseline", "run_pytest_jobs"]


@dataclass(frozen=True, slots=True)
class PytestJob:
    """Replace ``files`` (whole-file text) and run ``tests`` (node IDs)."""

    job_id: str
    tests: tuple[str, ...]
    files: Mapping[str, str] = field(default_factory=dict)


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


def _result(job: PytestJob, out: RunOutcome, hang_threshold_s: float) -> PytestJobResult:
    failing = out.failing()
    # A per-test timeout reports the test as failed; a failing run that reaches the threshold
    # contains a hang, which is not a valid kill.
    hung = bool(failing) and out.duration_s >= hang_threshold_s
    return PytestJobResult(
        job_id=job.job_id,
        passed=frozenset(t for t, o in out.outcomes.items() if o in ("passed", "skipped")),
        failed=tuple(failing),
        exit_code=out.exit_code if out.status == "ok" else None,
        timed_out=out.status == "timeout" or hung,
        collection_errors=out.import_failure,
        duration_s=out.duration_s,
    )


def run_pytest_jobs(
    ctx: BuildContext,
    repo_id: str,
    tree: Tree,
    jobs: Sequence[PytestJob],
    *,
    pythonpath: Sequence[str],
    timeout_s: float,
    per_test_timeout_s: float = 60.0,
    hang_threshold_s: float = math.inf,
    batch_size: int = 50,
    workers: int = 1,
    cpus: int = 2,
    memory_mb: int = 4096,
) -> dict[str, PytestJobResult]:
    """Run ``jobs`` against ``tree`` in the repository image, ``batch_size`` jobs per container.

    Args:
        ctx: Build context (sandbox, image, scratch space).
        repo_id: Repository whose image runs the tests.
        tree: Repository tree the jobs modify.
        jobs: Jobs with unique IDs.
        pythonpath: Import roots relative to the repository root.
        timeout_s: Timeout of one job's pytest invocation.
        per_test_timeout_s: Per-test timeout.
        hang_threshold_s: A failing job at least this long counts as timed out.
        batch_size: Jobs per sandbox call.
        workers: Sandbox calls in flight at once.
        cpus: CPU limit per container.
        memory_mb: Memory limit per container.

    Returns:
        Results by job ID. A batch whose container fails yields ``exit_code=None`` for each of
        its jobs; callers treat them as rejections.
    """
    image = ctx.repo_image(repo_id)
    by_id = {j.job_id: j for j in jobs}
    if len(by_id) != len(jobs):
        raise ValueError("job ids must be unique")
    batches = [list(jobs[i : i + batch_size]) for i in range(0, len(jobs), batch_size)]
    results: dict[str, PytestJobResult] = {}
    with tempfile.TemporaryDirectory(dir=ctx.scratch_dir) as tmp:
        root = Path(tmp)
        _write_tree(tree, root / "repo")

        def run(batch: list[PytestJob]) -> dict[str, RunOutcome]:
            return run_test_batch(
                ctx.sandbox,
                image,
                root / "repo",
                [TestRun(j.job_id, j.tests, dict(j.files)) for j in batch],
                pythonpath=pythonpath,
                scratch=root,
                per_test_timeout_s=per_test_timeout_s,
                total_timeout_s=timeout_s,
                cpus=cpus,
                memory_mb=memory_mb,
            )

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for batch, outcomes in zip(batches, pool.map(run, batches), strict=True):
                for job in batch:
                    out = outcomes[job.job_id]
                    if out.status == "infra":
                        ctx.logger.warning("pytest batch failed: %s", out.tail[-500:])
                    results[job.job_id] = _result(job, out, hang_threshold_s)
    return results


def run_jobs_after_baseline(
    ctx: BuildContext,
    repo_id: str,
    tree: Tree,
    baseline: PytestJob,
    jobs: Sequence[PytestJob],
    *,
    pythonpath: Sequence[str],
    timeout_s: float,
    per_test_cap_s: float,
    per_test_timeout_s: float | None = None,
    batch_size: int = 50,
    workers: int = 1,
    cpus: int = 2,
    memory_mb: int = 4096,
) -> dict[str, PytestJobResult]:
    """Run the clean ``baseline`` first, then ``jobs`` with a timeout derived from it.

    Without an explicit ``per_test_timeout_s`` the per-test limit is
    :func:`~envloom.materialize.testrun.derived_test_timeout` of the baseline duration, so
    looping modifications cost seconds instead of the verifier's limit per test. A failing job
    that reaches the limit (or five times the baseline) is reported as timed out.
    """

    def run(
        batch: Sequence[PytestJob], per_test: float, hang: float = math.inf
    ) -> dict[str, PytestJobResult]:
        return run_pytest_jobs(
            ctx,
            repo_id,
            tree,
            batch,
            pythonpath=pythonpath,
            timeout_s=timeout_s,
            per_test_timeout_s=per_test,
            hang_threshold_s=hang,
            batch_size=batch_size,
            workers=workers,
            cpus=cpus,
            memory_mb=memory_mb,
        )

    clean = run([baseline], per_test_cap_s)
    clean_s = clean[baseline.job_id].duration_s
    limit = per_test_timeout_s or derived_test_timeout(clean_s, per_test_cap_s)
    ctx.logger.info("build-time per-test timeout %.1f s for %s", limit, repo_id)
    rest = run(jobs, limit, max(limit, 5.0 * clean_s))
    return {**clean, **rest}
