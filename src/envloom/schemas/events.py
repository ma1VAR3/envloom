"""Session event log records (``docs/02`` §4.7).

The event log is append-only JSONL. Every teacher decision must be reproducible from the config, the
seed and the log prefix (D-10), so proposals record their candidates, scores and RNG scope.
Parse a line with :data:`EVENT_ADAPTER` (``EVENT_ADAPTER.validate_json(line)``).
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, JsonValue, TypeAdapter

from envloom.schemas._base import Record, VersionedRecord
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import GateResult
from envloom.schemas.variant import VariantSpec

__all__ = [
    "EVENT_ADAPTER",
    "BatchDeliveredEvent",
    "BatchDeliveredPayload",
    "BudgetExhaustedEvent",
    "BudgetExhaustedPayload",
    "CandidateRecord",
    "DeliveredTask",
    "Event",
    "ExplorationAdjustedEvent",
    "GateResultEvent",
    "GateResultPayload",
    "HoldoutProbeRequestedEvent",
    "JobProgressEvent",
    "JobProgressPayload",
    "LLMCostEvent",
    "LLMCostPayload",
    "MaterializeFailedEvent",
    "MaterializedEvent",
    "ModelUpdatedEvent",
    "NoteEvent",
    "PolicyAdvancedEvent",
    "ProposalEvent",
    "RolloutEvent",
    "RolloutsReportedEvent",
    "RolloutsReportedPayload",
    "SessionStartedEvent",
    "SessionStateChangedEvent",
    "SessionStateChangedPayload",
    "SnapshotEvent",
    "TeacherSettingsChangedEvent",
    "TeacherSettingsChangedPayload",
]


class _EventBase(VersionedRecord):
    seq: int = Field(ge=0)
    ts: AwareDatetime
    worker: str | None = None
    session_id: str | None = None
    """Session whose event log holds the event (``None`` for workspace events)."""


class SessionStartedPayload(Record):
    """Payload of ``session_started``."""

    config_hash: str
    seed: int = Field(ge=0)
    tool_version: str
    name: str | None = None
    """Session name (sessions only)."""
    resumed: bool = False
    """``True`` when an existing session was resumed rather than created."""


class SessionStartedEvent(_EventBase):
    """A session was created or resumed."""

    type: Literal["session_started"] = "session_started"
    payload: SessionStartedPayload


class PolicyAdvancedPayload(Record):
    """Payload of ``policy_advanced``."""

    policy_version: str
    train_steps_since_prev: int = Field(ge=0)
    parent_version: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class PolicyAdvancedEvent(_EventBase):
    """The trainer moved to a new checkpoint."""

    type: Literal["policy_advanced"] = "policy_advanced"
    payload: PolicyAdvancedPayload


class CandidateRecord(Record):
    """A scored candidate as recorded in a proposal (``docs/07`` §3, §8)."""

    variant_id: str
    kind: Literal["reuse", "new_variant", "new_repo"]
    task_id: str | None = None
    p_sample: float
    p_mean: float
    learning_value: float
    novelty: float
    info_bonus: float
    cost: float
    score: float


class ProposalPayload(Record):
    """Payload of ``proposal``."""

    request_id: str
    n: int = Field(ge=1)
    policy_version: str
    candidates: list[CandidateRecord]
    selected: list[str]
    rng_path: str
    eval_probes: list[str] = Field(default_factory=list)
    """Variant IDs of held-out probes chosen with the batch (``docs/07`` §5)."""


class ProposalEvent(_EventBase):
    """The teacher proposed a batch."""

    type: Literal["proposal"] = "proposal"
    payload: ProposalPayload


class MaterializedPayload(Record):
    """Payload of ``materialized``."""

    variant_id: str
    """The requested variant."""
    task_id: str
    gates_summary: dict[str, bool]
    duration_s: float = Field(ge=0.0)
    spec: VariantSpec | None = None
    """The spec the task was built from; sessions record it so their log is self-contained
    (replay). It has fewer units than the requested variant when the family dropped masked units."""


class MaterializedEvent(_EventBase):
    """A variant spec was materialized and passed its gates."""

    type: Literal["materialized"] = "materialized"
    payload: MaterializedPayload


class MaterializeFailedPayload(Record):
    """Payload of ``materialize_failed``."""

    variant_id: str
    failed_gates: list[str]
    reason: str = ""


class MaterializeFailedEvent(_EventBase):
    """A variant spec could not be materialized or failed gates."""

    type: Literal["materialize_failed"] = "materialize_failed"
    payload: MaterializeFailedPayload


class RolloutEvent(_EventBase):
    """A rollout result was reported."""

    type: Literal["rollout"] = "rollout"
    payload: RolloutResult


class ModelUpdatedPayload(Record):
    """Payload of ``model_updated``."""

    kind: Literal["online", "refit"]
    metrics: dict[str, float] = Field(default_factory=dict)


class ModelUpdatedEvent(_EventBase):
    """The difficulty model was updated."""

    type: Literal["model_updated"] = "model_updated"
    payload: ModelUpdatedPayload


class HoldoutProbeRequestedPayload(Record):
    """Payload of ``holdout_probe_requested``."""

    task_ids: list[str]


class HoldoutProbeRequestedEvent(_EventBase):
    """The teacher requested eval-only probes on held-out repos (``docs/07`` §5)."""

    type: Literal["holdout_probe_requested"] = "holdout_probe_requested"
    payload: HoldoutProbeRequestedPayload


class ExplorationAdjustedPayload(Record):
    """Payload of ``exploration_adjusted``."""

    old_weights: dict[str, float]
    new_weights: dict[str, float]
    reason: str


class ExplorationAdjustedEvent(_EventBase):
    """The overfitting detector changed novelty weights."""

    type: Literal["exploration_adjusted"] = "exploration_adjusted"
    payload: ExplorationAdjustedPayload


class SnapshotPayload(Record):
    """Payload of ``snapshot``."""

    seq: int = Field(ge=0)
    path: str


class SnapshotEvent(_EventBase):
    """A model + teacher state snapshot was written."""

    type: Literal["snapshot"] = "snapshot"
    payload: SnapshotPayload


class NotePayload(Record):
    """Payload of ``note``."""

    text: str


class NoteEvent(_EventBase):
    """Free-text annotation (e.g. operator comments)."""

    type: Literal["note"] = "note"
    payload: NotePayload


class JobProgressPayload(Record):
    """Payload of ``job_progress`` (``docs/17`` §2.3): a status change or progress report."""

    job_id: str
    name: str
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"]
    done: int = Field(default=0, ge=0)
    total: int | None = Field(default=None, ge=0)
    message: str = ""


class JobProgressEvent(_EventBase):
    """A job changed status or reported progress."""

    type: Literal["job_progress"] = "job_progress"
    payload: JobProgressPayload


class GateResultPayload(Record):
    """Payload of ``gate_result`` (``docs/11`` §1)."""

    variant_id: str | None = None
    task_id: str | None = None
    family: str | None = None
    result: GateResult


class GateResultEvent(_EventBase):
    """A validation gate finished on a task or candidate unit."""

    type: Literal["gate_result"] = "gate_result"
    payload: GateResultPayload


class LLMCostPayload(Record):
    """Payload of ``llm_cost`` (``docs/10`` §3): one LLM call and the running total."""

    provider: str
    model: str
    family: str | None = None
    role: str
    tier: int = Field(ge=0, le=3)
    cache_key: str
    from_cache: bool
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    """Cost of this call; ``0`` for cache hits, ``None`` when unknown (no price configured)."""
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    """Spend of this client so far, counted against ``budget_usd``."""
    budget_usd: float | None = Field(default=None, ge=0.0)


class LLMCostEvent(_EventBase):
    """An LLM call was made or served from the record/replay cache."""

    type: Literal["llm_cost"] = "llm_cost"
    payload: LLMCostPayload


class DeliveredTask(Record):
    """One task of a delivered batch."""

    task_id: str
    variant_id: str
    group_size: int = Field(ge=1)
    substituted_for: str | None = None
    """Variant ID of the selected spec this task replaces because it was not ready."""


class BatchDeliveredPayload(Record):
    """Payload of ``batch_delivered``: what ``next_batch`` actually handed to the trainer."""

    request_id: str
    requested: int = Field(ge=0)
    tasks: list[DeliveredTask]
    status: Literal["full", "partial", "empty"]
    """``empty`` is the explicit "buffer empty" signal (``docs/17`` §6 E-09)."""


class BatchDeliveredEvent(_EventBase):
    """A session delivered tasks for a proposal (after substitutions, ``docs/07`` §7)."""

    type: Literal["batch_delivered"] = "batch_delivered"
    payload: BatchDeliveredPayload


class RolloutsReportedPayload(Record):
    """Payload of ``rollouts_reported``: one ``Session.report`` call."""

    results: list[RolloutResult]
    """New results, in report order; each carries its verifier ``signals`` (E-12)."""
    duplicates: list[str] = Field(default_factory=list)
    """Rollout IDs that were already reported and are ignored."""


class RolloutsReportedEvent(_EventBase):
    """Rollout results were reported to a session (one event per ``report`` call)."""

    type: Literal["rollouts_reported"] = "rollouts_reported"
    payload: RolloutsReportedPayload


class SessionStateChangedPayload(Record):
    """Payload of ``session_state_changed``."""

    state: Literal["active", "paused", "stopped"]
    reason: str = ""


class SessionStateChangedEvent(_EventBase):
    """A session was paused, resumed or stopped (``docs/17`` §6 E-08)."""

    type: Literal["session_state_changed"] = "session_state_changed"
    payload: SessionStateChangedPayload


class BudgetExhaustedPayload(Record):
    """Payload of ``budget_exhausted``."""

    budget: Literal["max_rollouts", "max_cost_usd"]
    limit: float = Field(ge=0.0)
    used: float = Field(ge=0.0)


class BudgetExhaustedEvent(_EventBase):
    """A session budget was reached; the session stops proposing tasks (E-08)."""

    type: Literal["budget_exhausted"] = "budget_exhausted"
    payload: BudgetExhaustedPayload


class TeacherSettingsChangedPayload(Record):
    """Payload of ``teacher_settings_changed``."""

    teacher: dict[str, JsonValue]
    """The complete new ``teacher:`` settings."""
    changed: list[str]
    """Top-level keys whose value changed."""


class TeacherSettingsChangedEvent(_EventBase):
    """Teacher settings changed mid-session (``docs/17`` §6 E-10); replay applies it in order."""

    type: Literal["teacher_settings_changed"] = "teacher_settings_changed"
    payload: TeacherSettingsChangedPayload


Event = Annotated[
    SessionStartedEvent
    | PolicyAdvancedEvent
    | ProposalEvent
    | MaterializedEvent
    | MaterializeFailedEvent
    | RolloutEvent
    | ModelUpdatedEvent
    | HoldoutProbeRequestedEvent
    | ExplorationAdjustedEvent
    | SnapshotEvent
    | NoteEvent
    | JobProgressEvent
    | GateResultEvent
    | LLMCostEvent
    | BatchDeliveredEvent
    | RolloutsReportedEvent
    | SessionStateChangedEvent
    | BudgetExhaustedEvent
    | TeacherSettingsChangedEvent,
    Field(discriminator="type"),
]
"""Any event-log record, discriminated by ``type``."""

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
