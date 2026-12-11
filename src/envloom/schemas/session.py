"""Session records and the versioned session status (``docs/08`` §1, ``docs/17`` §6 E-07).

:class:`SessionRecord` is written once to ``sessions/<session_id>/session.json`` when a session is
created and indexed in the catalog. :class:`SessionStatus` is what ``Session.status()`` returns; its
JSON Schema is published as ``schemas/session_status.schema.json`` so dashboards can rely on it.
"""

from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue

from envloom.schemas._base import Record, VersionedRecord

__all__ = [
    "AbilityStatus",
    "BudgetStatus",
    "CalibrationStatus",
    "CountsStatus",
    "CoverageStatus",
    "GroupStatus",
    "HoldoutStatus",
    "LeaseStatus",
    "PrefetchStatus",
    "SessionRecord",
    "SessionState",
    "SessionStatus",
]

#: Lifecycle state of a session. ``exhausted``: a budget was reached (no more proposals).
SessionState = Literal["active", "paused", "stopped", "exhausted"]


class SessionRecord(VersionedRecord):
    """Identity of a session: written once at creation (``sessions/<id>/session.json``)."""

    session_id: str = Field(pattern=r"^s-[0-9A-Z]{26}$")
    name: str = Field(min_length=1, max_length=200)
    seed: int = Field(ge=0)
    initial_policy_version: str
    config_hash: str
    """SHA-256 of the frozen effective configuration (``sessions/<id>/config.yaml``)."""
    tool_version: str
    created_at: AwareDatetime


class AbilityStatus(Record):
    """Posterior ability of the current policy version."""

    policy_version: str
    mean: float
    sd: float = Field(ge=0.0)
    ci90: tuple[float, float]


class CalibrationStatus(Record):
    """Predicted (before learning from them) versus observed rewards of reported rollouts."""

    n: int = Field(ge=0)
    predicted_mean: float | None = None
    observed_mean: float | None = None


class GroupStatus(Record):
    """Completed GRPO groups and the share without learning signal (all equal rewards)."""

    completed: int = Field(ge=0)
    zero_variance: int = Field(ge=0)
    zero_variance_share: float | None = None
    all_pass: int = Field(ge=0)
    all_fail: int = Field(ge=0)


class CoverageStatus(Record):
    """How the delivered tasks spread over repositories, families and units."""

    training_repos: int = Field(ge=0)
    repos_used: int = Field(ge=0)
    units_seen: int = Field(ge=0)
    tasks_delivered: int = Field(ge=0)
    repo_share: dict[str, float] = Field(default_factory=dict)
    family_share: dict[str, float] = Field(default_factory=dict)


class HoldoutStatus(Record):
    """Held-out probes and the train/holdout gap (``docs/07`` §5).

    ``gap`` is the training residual minus the holdout residual (residual = observed minus
    predicted mean reward). A growing positive gap means the policy improves on training repos
    faster than the model expects it to on held-out ones.
    """

    holdout_repos: int = Field(ge=0)
    probes_pending: int = Field(ge=0)
    probes_delivered: int = Field(ge=0)
    train: CalibrationStatus
    holdout: CalibrationStatus
    gap: float | None = None


class PrefetchStatus(Record):
    """Background materialization (``docs/07`` §7)."""

    pending: int = Field(ge=0)
    ready: int = Field(ge=0)
    failed: int = Field(ge=0)
    ready_by_pair: dict[str, int] = Field(default_factory=dict)
    """Ready tasks per ``<repo_id>/<family>``."""


class CountsStatus(Record):
    """Running counters of a session."""

    proposals: int = Field(ge=0)
    tasks_delivered: int = Field(ge=0)
    substitutions: int = Field(ge=0)
    empty_slots: int = Field(ge=0)
    rollouts: int = Field(ge=0)
    learning_rollouts: int = Field(ge=0)
    infra_errors: int = Field(ge=0)
    eval_only: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    materialized: int = Field(ge=0)
    materialize_failed: int = Field(ge=0)
    policy_versions: int = Field(ge=0)
    train_steps: int = Field(ge=0)


class BudgetStatus(Record):
    """Session budgets and their use (``docs/17`` §6 E-08)."""

    max_rollouts: int | None = None
    max_cost_usd: float | None = None
    exhausted: Literal["max_rollouts", "max_cost_usd"] | None = None


class LeaseStatus(Record):
    """The single-writer lease held by this session object (E-06)."""

    holder: str
    expires_at: AwareDatetime | None = None


class SessionStatus(VersionedRecord):
    """``Session.status()``: a versioned, JSON-serializable view of a session (E-07)."""

    session_id: str
    name: str
    state: SessionState
    state_reason: str = ""
    policy_version: str
    ability: AbilityStatus
    calibration: CalibrationStatus
    calibration_current_version: CalibrationStatus
    groups: GroupStatus
    coverage: CoverageStatus
    holdout: HoldoutStatus
    prefetch: PrefetchStatus
    counts: CountsStatus
    budgets: BudgetStatus
    next_seq: int = Field(ge=0)
    last_snapshot_seq: int | None = None
    lease: LeaseStatus | None = None
    teacher: dict[str, JsonValue] | None = None
    """The teacher's own diagnostics (e.g. ``theta_train``, ``theta_holdout``, ``gap``), if any."""
