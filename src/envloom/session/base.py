"""Online session API (``docs/08`` §1, D-04, D-19).

A session attaches envloom to a training run: :class:`TaskSource` hands tasks to the trainer and
:meth:`Session.report` receives rollout results. Implementations land in Phase 3.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import Field, JsonValue

from envloom.difficulty.base import Prediction
from envloom.schemas._base import Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec

__all__ = ["Session", "TaskHandle", "TaskSource"]


class TaskHandle(Record):
    """A task handed to the trainer."""

    task_id: str
    path: Path
    """Harbor task directory."""
    group_size: int = Field(ge=1)
    is_eval_only: bool = False
    """If true the trainer must not use these rollouts for gradients (held-out probes)."""
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


@runtime_checkable
class TaskSource(Protocol):
    """Streams tasks chosen by the teacher. Also usable as a plain iterator of single tasks."""

    def next_batch(self, n: int) -> list[TaskHandle]:
        """Return up to ``n`` ready tasks without blocking on materialization."""
        ...

    def __iter__(self) -> Iterator[TaskHandle]:
        """Yield tasks one at a time, indefinitely."""
        ...


@runtime_checkable
class Session(Protocol):
    """An online session bound to one training run (``docs/08`` §1)."""

    @property
    def session_id(self) -> str:
        """Session ID (``s-<ULID>``)."""
        ...

    @property
    def policy_version(self) -> str:
        """Current policy version."""
        ...

    def task_source(self) -> TaskSource:
        """The task source for this session."""
        ...

    def report(self, results: Sequence[RolloutResult]) -> None:
        """Record rollout results (may be from older policy versions)."""
        ...

    def advance(self, policy_version: str, train_steps: int) -> None:
        """Move to a new checkpoint."""
        ...

    def predict(
        self, task_or_spec: str | VariantSpec, policy_version: str | None = None
    ) -> Prediction:
        """Predicted outcome for a task ID or variant spec."""
        ...

    def siblings(self, task_id: str, move: str) -> list[VariantSpec]:
        """Neighbouring variants along a move (e.g. ``"easier"``) in the variant graph."""
        ...

    def snapshot(self) -> Path:
        """Write a model + teacher state snapshot; returns its path."""
        ...

    def close(self) -> None:
        """Flush the event log, snapshot, and release resources."""
        ...
