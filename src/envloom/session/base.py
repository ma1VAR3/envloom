"""Online session API (``docs/08`` §1, D-04, D-19).

A session attaches envloom to a training run: :class:`TaskSource` hands tasks to the trainer and
:meth:`Session.report` receives rollout results. The workspace-backed implementation is
:class:`envloom.session.core.OnlineSession`, created with ``Workspace.session(...)``.
"""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue

from envloom.config.models import TeacherConfig
from envloom.difficulty.base import Prediction
from envloom.schemas._base import Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import SessionStatus
from envloom.schemas.variant import VariantSpec

__all__ = ["BatchStatus", "Session", "TaskBatch", "TaskHandle", "TaskSource"]

#: Why a batch has the size it has. ``empty``: nothing was ready (the explicit "buffer empty"
#: signal, E-09); ``paused``/``stopped``/``exhausted``: the session is not proposing.
BatchStatus = Literal["full", "partial", "empty", "paused", "stopped", "exhausted"]


class TaskHandle(Record):
    """A task handed to the trainer."""

    task_id: str
    path: Path
    """Local Harbor task directory (for object stores: the local working-set copy)."""
    group_size: int = Field(ge=1)
    is_eval_only: bool = False
    """If true the trainer must not use these rollouts for gradients (held-out probes)."""
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    ref: str | None = None
    """Workspace storage key of the task directory (``tasks/<task_id>``), for remote workers."""


class TaskBatch(list[TaskHandle]):
    """The result of :meth:`TaskSource.next_batch`: a list of handles plus why it has that size.

    A plain ``list`` for trainers that do not care; ``status`` and ``request_id`` tell the others
    whether the session had nothing ready (``empty``), is paused, stopped or out of budget.
    """

    def __init__(
        self,
        handles: Sequence[TaskHandle] = (),
        *,
        status: BatchStatus = "full",
        request_id: str | None = None,
    ) -> None:
        super().__init__(handles)
        self.status: BatchStatus = status
        self.request_id = request_id

    def __repr__(self) -> str:
        return f"TaskBatch({len(self)} tasks, status={self.status!r})"


@runtime_checkable
class TaskSource(Protocol):
    """Streams tasks chosen by the teacher. Also usable as a plain iterator of single tasks."""

    def next_batch(self, n: int) -> list[TaskHandle]:
        """Return up to ``n`` ready tasks without blocking on materialization.

        Implementations may accept a ``timeout`` keyword (seconds to wait for selected tasks that
        are still being built; ``0`` never waits) and return a :class:`TaskBatch`.
        """
        ...

    def __iter__(self) -> Iterator[TaskHandle]:
        """Yield tasks one at a time until the session stops proposing."""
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

    def holdout_tasks(self) -> list[TaskHandle]:
        """Pending eval-only probes on held-out repos (``docs/07`` §5); report them as eval-only."""
        ...

    def status(self) -> SessionStatus:
        """Versioned status (``docs/17`` §6 E-07)."""
        ...

    def pause(self, reason: str = "") -> None:
        """Stop proposing until :meth:`resume`; reports are still accepted."""
        ...

    def resume(self, reason: str = "") -> None:
        """Propose again after :meth:`pause`."""
        ...

    def stop(self, reason: str = "") -> None:
        """Stop proposing for good; reports of in-flight rollouts are still accepted."""
        ...

    def update_settings(self, changes: TeacherConfig | Mapping[str, Any]) -> TeacherConfig:
        """Change teacher settings mid-session as a logged event (E-10); returns the new ones."""
        ...

    def snapshot(self) -> str:
        """Write a model + teacher state snapshot; returns its storage key."""
        ...

    def close(self) -> None:
        """Flush the event log, snapshot, and release resources."""
        ...
