"""Job handles and executors (``docs/17`` §2.3, D-28).

``ws.onboard``, ``ws.build_assets``, ``ws.generate`` and ``ws.calibrate`` return a
:class:`JobHandle` and do not block. Jobs are idempotent and resumable (``docs/09`` §6), so
executors may retry them.
"""

from collections.abc import Callable, Iterator
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue

from envloom.schemas._base import Record

__all__ = ["JobExecutor", "JobFn", "JobHandle", "JobProgress", "JobReporter", "JobStatus"]

JobStatus = Literal["pending", "running", "succeeded", "failed", "cancelled"]


class JobProgress(Record):
    """A progress snapshot of a job."""

    job_id: str
    status: JobStatus
    done: int = Field(default=0, ge=0)
    total: int | None = Field(default=None, ge=0)
    message: str = ""


@runtime_checkable
class JobReporter(Protocol):
    """Passed to a running job so it can report progress and observe cancellation."""

    def progress(self, done: int, total: int | None = None, message: str = "") -> None:
        """Report progress; also emitted as a ``job_progress`` event."""
        ...

    @property
    def cancelled(self) -> bool:
        """Whether cancellation was requested; long jobs check this between steps."""
        ...


JobFn = Callable[[JobReporter], JsonValue]
"""A job body: receives a reporter and returns a JSON-serializable result."""


@runtime_checkable
class JobHandle(Protocol):
    """Handle to a submitted job."""

    @property
    def job_id(self) -> str:
        """Stable job ID (``j-<ulid>``)."""
        ...

    def status(self) -> JobStatus:
        """Current status."""
        ...

    def progress(self) -> JobProgress:
        """Latest progress snapshot."""
        ...

    def wait(self, timeout_s: float | None = None) -> JsonValue:
        """Block until done and return the result.

        Raises:
            envloom.errors.JobFailedError: If the job failed or was cancelled.
            TimeoutError: If ``timeout_s`` elapsed first.
        """
        ...

    def cancel(self) -> None:
        """Request cancellation (cooperative)."""
        ...

    def events(self) -> Iterator[JobProgress]:
        """Progress snapshots so far, in order."""
        ...


@runtime_checkable
class JobExecutor(Protocol):
    """Runs jobs. Default: an in-process thread pool (``backends.executor.kind: inprocess``)."""

    def submit(self, name: str, fn: JobFn) -> JobHandle:
        """Schedule ``fn`` and return immediately."""
        ...

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting jobs; optionally wait for running ones."""
        ...
