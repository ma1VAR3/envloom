"""Session event log records (``docs/02`` §4.7).

The event log is append-only JSONL. Every teacher decision must be reproducible from the config, the
seed and the log prefix (D-10), so proposals record their candidates, scores and RNG scope.
Parse a line with :data:`EVENT_ADAPTER` (``EVENT_ADAPTER.validate_json(line)``).
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, JsonValue, TypeAdapter

from envloom.schemas._base import Record, VersionedRecord
from envloom.schemas.rollout import RolloutResult

__all__ = [
    "EVENT_ADAPTER",
    "CandidateRecord",
    "Event",
    "ExplorationAdjustedEvent",
    "HoldoutProbeRequestedEvent",
    "MaterializeFailedEvent",
    "MaterializedEvent",
    "ModelUpdatedEvent",
    "NoteEvent",
    "PolicyAdvancedEvent",
    "ProposalEvent",
    "RolloutEvent",
    "SessionStartedEvent",
    "SnapshotEvent",
]


class _EventBase(VersionedRecord):
    seq: int = Field(ge=0)
    ts: AwareDatetime
    worker: str | None = None


class SessionStartedPayload(Record):
    """Payload of ``session_started``."""

    config_hash: str
    seed: int = Field(ge=0)
    tool_version: str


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


class ProposalEvent(_EventBase):
    """The teacher proposed a batch."""

    type: Literal["proposal"] = "proposal"
    payload: ProposalPayload


class MaterializedPayload(Record):
    """Payload of ``materialized``."""

    variant_id: str
    task_id: str
    gates_summary: dict[str, bool]
    duration_s: float = Field(ge=0.0)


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
    | NoteEvent,
    Field(discriminator="type"),
]
"""Any event-log record, discriminated by ``type``."""

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
