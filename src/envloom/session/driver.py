"""Drive a session with envloom's own rollout runner acting as the trainer.

Used by batch generation (:mod:`envloom.session.generate`), by evaluation scripts and by the
Phase 3 exit tests: ``next_batch`` → one group of rollouts per delivered task through a
:class:`~envloom.runner.base.Runner` → ``report``. The runner fills ``usage.cost_usd`` per rollout,
which is what session budgets count (``session.budgets.max_cost_usd``); ``llm_cost`` events are for
observers and are not consumed by the session.
"""

import logging
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from envloom.runner.base import BuiltinAgent, Runner, RunRequest
from envloom.schemas.profile import TargetProfile
from envloom.schemas.rollout import RolloutResult
from envloom.session.base import TaskBatch, TaskHandle
from envloom.session.core import OnlineSession

__all__ = ["DrivenBatch", "estimate_batch_cost", "run_batch", "run_probes"]

_log = logging.getLogger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9._:-]")


def _segment(text: str) -> str:
    """``text`` as a trajectory-key-safe ID fragment (unsafe characters become ``-``)."""
    return _UNSAFE.sub("-", text) or "x"


@dataclass(slots=True)
class DrivenBatch:
    """One driven step: the delivered batch and the reported results."""

    batch: TaskBatch
    results: list[RolloutResult] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        """Reported cost of the step's rollouts."""
        return sum(r.usage.cost_usd or 0.0 for r in self.results)


def _request(
    session: OnlineSession,
    handle: TaskHandle,
    agent: TargetProfile | BuiltinAgent,
    tag: str,
    *,
    eval_only: bool,
) -> RunRequest:
    group = f"{session.session_id}.{_segment(tag)}.{handle.task_id}"
    return RunRequest(
        task_dir=handle.path,
        agent=agent,
        n=handle.group_size,
        policy_version=session.policy_version,
        owner_id=session.session_id,
        rollout_ids=[f"{group}.{k}" for k in range(handle.group_size)],
        group_id=group,
        is_eval_only=eval_only,
    )


def _run_all(runner: Runner, requests: Sequence[RunRequest]) -> list[RolloutResult]:
    if not requests:
        return []
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        batches = list(pool.map(runner.run, requests))
    return [r for batch in batches for r in batch]


def estimate_batch_cost(
    runner: Runner,
    agent: TargetProfile | BuiltinAgent,
    group_size: int,
    n_tasks: int,
) -> tuple[float, float] | None:
    """(low, high) cost of ``n_tasks`` groups of ``group_size`` rollouts, if prices are known."""
    probe = RunRequest(task_dir=Path(), agent=agent, n=group_size, policy_version="estimate")
    one = runner.estimate_cost_usd(probe)
    if one is None:
        return None
    return one[0] * n_tasks, one[1] * n_tasks


def run_batch(
    session: OnlineSession,
    runner: Runner,
    agent: TargetProfile | BuiltinAgent,
    n: int,
    *,
    timeout: float | None = None,
) -> DrivenBatch:
    """Ask for ``n`` tasks, run one group per task with ``runner`` and report the results.

    Rollout IDs are ``<session_id>.<request_id>.<task_id>.<k>`` (the group ID drops ``.<k>``), so
    they are unique across sessions in the catalog and valid trajectory key segments;
    trajectories are stored under the session ID (E-11). All groups of the batch run
    concurrently (the runner bounds concurrency).

    Args:
        session: The session (its current policy version labels the results).
        runner: Executes the rollouts.
        agent: The profile under training or evaluation (or a built-in agent).
        n: Tasks to ask for.
        timeout: Passed to ``next_batch``.

    Returns:
        The batch and the results reported (empty when the batch was empty, paused, stopped or
        exhausted).
    """
    batch = session.next_batch(n, timeout=timeout)
    if not batch:
        return DrivenBatch(batch)
    tag = batch.request_id or "adhoc"
    requests = [_request(session, h, agent, tag, eval_only=False) for h in batch]
    results = _run_all(runner, requests)
    session.report(results)
    _log.info(
        "session %s: %s ran %d rollouts on %d tasks",
        session.name,
        tag,
        len(results),
        len(batch),
    )
    return DrivenBatch(batch, results)


def run_probes(
    session: OnlineSession, runner: Runner, agent: TargetProfile | BuiltinAgent, tag: str
) -> list[RolloutResult]:
    """Run and report the session's pending eval-only holdout probes (``docs/07`` §5).

    ``tag`` makes the rollout IDs unique (e.g. the policy version the probes ran at).
    """
    handles = session.holdout_tasks()
    requests = [_request(session, h, agent, f"probe-{tag}", eval_only=True) for h in handles]
    results = _run_all(runner, requests)
    if results:
        session.report(results)
    return results
