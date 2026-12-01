"""Rollout runner interface (``docs/08`` §5).

The runner executes agents on materialized Harbor tasks for **offline** calibration and for gate
checks (``oracle``/``nop`` agents). Online training rollouts are run by the user's trainer,
not here.
"""

from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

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


@runtime_checkable
class Runner(Protocol):
    """Executes rollouts and returns their results, classifying infrastructure errors (D-18)."""

    def run(self, request: RunRequest) -> list[RolloutResult]:
        """Run the request; results with ``infra_error`` are retried once before being returned."""
        ...

    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """Return a (low, high) cost estimate for the request, or ``None`` if pricing is unknown."""
        ...
