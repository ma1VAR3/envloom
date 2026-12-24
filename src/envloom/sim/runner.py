"""A :class:`~envloom.runner.base.Runner` backed by a simulated student (``docs/13`` §E1).

:class:`SimulatedRunner` lets batch generation, sessions driven by envloom's own runner and
evaluation scripts run on a synthetic workspace without models or sandboxes: it reads the variant
spec from a stub task's ``task.toml`` metadata and asks a :class:`~envloom.sim.SimulatedStudent`
for one group of rollouts. A fixed price per rollout exercises budgets.
"""

import threading
from pathlib import Path

from envloom.errors import EnvloomError
from envloom.gates.harness import read_task_metadata
from envloom.ids import make_task_id
from envloom.runner.base import RunRequest
from envloom.schemas.rollout import RolloutResult, Usage
from envloom.schemas.variant import VariantSpec
from envloom.sim.student import SimulatedStudent

__all__ = ["SimulatedRunner"]


def _spec_of_stub(task_dir: Path) -> VariantSpec:
    meta = read_task_metadata(task_dir)
    if not meta.get("simulated"):
        raise EnvloomError(f"{task_dir} is not a synthetic stub task")
    return VariantSpec.create(
        repo_id=str(meta["repo_id"]),
        repo_asset_version=str(meta["repo_asset_version"]),
        family=str(meta["family"]),
        family_version=str(meta["family_version"]),
        unit_ids=[str(u) for u in meta["unit_ids"]],
        knobs=dict(meta["knobs"]),
    )


class SimulatedRunner:
    """Rolls out synthetic stub tasks with a simulated student (see the module docstring).

    The student's *current* version produces every rollout; results carry the request's
    ``policy_version`` and rollout IDs. Agents other than profiles are rejected. Thread-safe.

    Args:
        student: The simulated policy (not trained by the runner).
        cost_per_rollout_usd: Reported ``usage.cost_usd`` of each rollout (and the estimate).
    """

    def __init__(self, student: SimulatedStudent, *, cost_per_rollout_usd: float = 0.0) -> None:
        self.student = student
        self.cost_per_rollout_usd = cost_per_rollout_usd
        self.calls = 0
        self._lock = threading.Lock()

    def run(self, request: RunRequest) -> list[RolloutResult]:
        """Run ``request.n`` simulated rollouts as one group."""
        if isinstance(request.agent, str):
            raise EnvloomError("SimulatedRunner runs target profiles only")
        spec = _spec_of_stub(request.task_dir)
        task_id = make_task_id(request.task_dir)
        with self._lock:  # the student's sequence counters are not thread-safe
            self.calls += 1
            raw = self.student.rollouts(
                spec, request.n, group_id=request.group_id, is_eval_only=request.is_eval_only
            )
        ids = request.rollout_ids or [r.rollout_id for r in raw]
        usage = Usage(steps=1, cost_usd=self.cost_per_rollout_usd)
        return [
            r.model_copy(
                update={
                    "task_id": task_id,
                    "policy_version": request.policy_version,
                    "rollout_id": rid,
                    "usage": usage,
                }
            )
            for r, rid in zip(raw, ids, strict=True)
        ]

    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """Exactly ``n`` times the fixed price."""
        cost = self.cost_per_rollout_usd * request.n
        return cost, cost
