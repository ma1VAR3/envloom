"""Rollout runner interface (``docs/08`` §5).

The runner executes agents on materialized Harbor tasks for **offline** calibration, batch
generation and gate checks (``oracle``/``nop`` agents). Online training rollouts are run by the
user's trainer, not here. Two implementations ship: :class:`envloom.runner.agent.AgentRunner`
(built-in agent on any ``SandboxBackend``, the default) and
:class:`envloom.runner.harbor.HarborRunner` (Harbor's agents through the ``harbor`` CLI).
"""

from pathlib import Path
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from envloom.schemas._base import Record
from envloom.schemas.profile import TargetProfile
from envloom.schemas.rollout import RolloutResult

__all__ = ["BuiltinAgent", "RunRequest", "Runner"]

BuiltinAgent = Literal["oracle", "nop"]


class RunRequest(Record):
    """Run ``n`` attempts of an agent on one task."""

    task_dir: Path
    agent: TargetProfile | BuiltinAgent
    n: int = Field(default=1, ge=1)
    policy_version: str = Field(min_length=1)
    timeout_s: int | None = Field(default=None, ge=1)
    owner_id: str | None = None
    """Session or calibration run that owns the rollouts; their trajectories are stored at
    ``trajectories/<owner_id>/<rollout_id>.json`` (E-11). ``None``: trajectories are not stored."""
    rollout_ids: list[str] | None = None
    """One caller-unique ID per attempt (``n`` of them); generated when omitted."""
    group_id: str | None = None
    is_eval_only: bool = False

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        if self.rollout_ids is not None and len(self.rollout_ids) != self.n:
            raise ValueError("rollout_ids must have exactly n entries")
        return self


@runtime_checkable
class Runner(Protocol):
    """Executes rollouts and returns their results, classifying infrastructure errors (D-18)."""

    def run(self, request: RunRequest) -> list[RolloutResult]:
        """Run the request; results with ``infra_error`` are retried once before being returned."""
        ...

    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """Return a (low, high) cost estimate for the request, or ``None`` if pricing is unknown."""
        ...
