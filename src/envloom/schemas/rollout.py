"""Rollout results reported by trainers or the runner (``docs/02`` §4.6)."""

from typing import Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from envloom.schemas._base import InfraErrorKind, Record, VersionedRecord
from envloom.schemas.verifier import UnitOutcome

__all__ = ["RolloutResult", "RolloutUnit", "Usage"]


class RolloutUnit(Record):
    """Outcome of one unit in one rollout (copied from ``units.json``)."""

    unit_id: str
    outcome: UnitOutcome


class Usage(Record):
    """Optional resource usage of a rollout; used for cost reports and the cost model."""

    steps: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    wall_s: float | None = Field(default=None, ge=0.0)
    cost_usd: float | None = Field(default=None, ge=0.0)


class RolloutResult(VersionedRecord):
    """What ``Session.report()`` receives for one rollout.

    ``policy_version`` is the model state that *produced* the rollout, which may lag the session's
    current version under asynchronous training (D-19).
    """

    task_id: str = Field(pattern=r"^t-[0-9a-f]{16}$")
    policy_version: str = Field(min_length=1)
    rollout_id: str = Field(min_length=1)
    group_id: str | None = None
    reward: float | None = None
    units: list[RolloutUnit] = Field(default_factory=list)
    regressions: int = Field(default=0, ge=0)
    infra_error: bool = False
    infra_error_kind: InfraErrorKind | None = None
    usage: Usage = Field(default_factory=Usage)
    is_eval_only: bool = False
    trajectory_ref: str | None = None
    """Where the trajectory is stored: a workspace storage key
    ``trajectories/<owner_id>/<rollout_id>.json`` (``owner_id`` is the session ID for sessions) or
    an external URI (``scheme://…``), passed through untouched (``docs/17`` §6 E-11)."""
    signals: dict[str, JsonValue] = Field(default_factory=dict)
    """Non-scoring verifier observations copied from ``units.json`` (tamper indicators etc.,
    ``docs/11`` §2); carried into the session's ``rollouts_reported`` events (E-12)."""
    timestamp: AwareDatetime | None = None
    worker_id: str | None = None

    @model_validator(mode="after")
    def _check_infra(self) -> Self:
        if self.infra_error_kind is not None and not self.infra_error:
            raise ValueError("infra_error_kind is set but infra_error is false")
        return self

    @property
    def usable_for_learning(self) -> bool:
        """Whether the difficulty model may learn from this rollout (D-18)."""
        return not self.infra_error
