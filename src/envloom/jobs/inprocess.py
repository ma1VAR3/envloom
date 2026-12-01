"""In-process job executor: a thread pool (``docs/17`` §2.3, D-28).

Jobs are I/O-bound in practice (containers, object stores, LLM calls), so threads give useful
parallelism without pickling job bodies. CPU-heavy work belongs in containers or subprocesses.

Cancellation is cooperative: :meth:`InProcessJobHandle.cancel` sets a flag that the job reads from
``reporter.cancelled``. A job that has not started yet never runs. A running job that was asked to
cancel ends as ``cancelled`` however it returns, and its result is discarded.
"""

import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from pydantic import JsonValue

from envloom.errors import EnvloomError, JobFailedError
from envloom.events.base import EventBus
from envloom.events.bus import new_event
from envloom.ids import make_session_id
from envloom.jobs.base import JobFn, JobProgress, JobStatus
from envloom.schemas.events import JobProgressEvent, JobProgressPayload

__all__ = ["InProcessExecutor", "InProcessJobHandle", "make_job_id"]

_log = logging.getLogger(__name__)
_TERMINAL: frozenset[JobStatus] = frozenset({"succeeded", "failed", "cancelled"})


def make_job_id(timestamp_ms: int | None = None, randomness: bytes | None = None) -> str:
    """Build a time-sortable job ID ``j-<ULID>`` (same ULID scheme as session IDs)."""
    return "j-" + make_session_id(timestamp_ms, randomness)[2:]


class InProcessJobHandle:
    """Handle of a job running in an :class:`InProcessExecutor`; also its reporter."""

    def __init__(self, job_id: str, name: str, events: EventBus | None) -> None:
        self._job_id = job_id
        self.name = name
        self._events = events
        self._cond = threading.Condition()
        self._cancel = threading.Event()
        self._history: list[JobProgress] = []
        self._latest = JobProgress(job_id=job_id, status="pending")
        self._result: JsonValue = None
        self._error: BaseException | None = None
        self._record(self._latest)

    # --- JobHandle ---
    @property
    def job_id(self) -> str:
        """Stable job ID."""
        return self._job_id

    def status(self) -> JobStatus:
        """Current status."""
        return self._latest.status

    def progress(self) -> JobProgress:
        """Latest progress snapshot."""
        return self._latest

    def wait(self, timeout_s: float | None = None) -> JsonValue:
        """Block until the job ends and return its result.

        Raises:
            JobFailedError: If the job failed or was cancelled.
            TimeoutError: If ``timeout_s`` elapsed first.
        """
        with self._cond:
            if not self._cond.wait_for(lambda: self._latest.status in _TERMINAL, timeout_s):
                raise TimeoutError(f"job {self._job_id} ({self.name}) still {self.status()}")
        if self._latest.status == "cancelled":
            raise JobFailedError(f"job {self._job_id} ({self.name}) was cancelled")
        if self._latest.status == "failed":
            raise JobFailedError(
                f"job {self._job_id} ({self.name}) failed: {self._error!r}"
            ) from self._error
        return self._result

    def cancel(self) -> None:
        """Request cancellation (cooperative)."""
        self._cancel.set()

    def events(self) -> Iterator[JobProgress]:
        """Progress snapshots so far, in order."""
        with self._cond:
            return iter(list(self._history))

    # --- JobReporter ---
    @property
    def cancelled(self) -> bool:
        """Whether cancellation was requested."""
        return self._cancel.is_set()

    def report(self, done: int, total: int | None = None, message: str = "") -> None:
        """Record progress of the running job (the reporter's ``progress``)."""
        if self._latest.status in _TERMINAL:
            return
        self._record(
            JobProgress(
                job_id=self._job_id, status="running", done=done, total=total, message=message
            )
        )

    # --- internals ---
    def _set_status(self, status: JobStatus, message: str = "") -> None:
        prev = self._latest
        self._record(prev.model_copy(update={"status": status, "message": message}))

    def _record(self, snap: JobProgress) -> None:
        with self._cond:
            self._latest = snap
            self._history.append(snap)
            self._cond.notify_all()
        if self._events is not None:
            payload = JobProgressPayload(name=self.name, **snap.model_dump())
            try:
                self._events.publish(new_event(JobProgressEvent, payload))
            except EnvloomError:
                _log.debug("job %s: event bus closed; progress not published", self._job_id)

    def _run(self, fn: JobFn) -> None:
        if self._cancel.is_set():
            self._set_status("cancelled", "cancelled before start")
            return
        self._set_status("running")
        try:
            result = fn(_Reporter(self))
        except Exception as exc:
            self._error = exc
            if self._cancel.is_set():
                self._set_status("cancelled", f"cancelled: {exc}")
            else:
                _log.warning("job %s (%s) failed: %r", self._job_id, self.name, exc)
                self._set_status("failed", repr(exc))
            return
        if self._cancel.is_set():
            self._set_status("cancelled", "cancelled while running")
            return
        self._result = result
        self._set_status("succeeded")


class _Reporter:
    """The :class:`~envloom.jobs.JobReporter` passed to job bodies."""

    def __init__(self, handle: InProcessJobHandle) -> None:
        self._handle = handle

    def progress(self, done: int, total: int | None = None, message: str = "") -> None:
        self._handle.report(done, total, message)

    @property
    def cancelled(self) -> bool:
        return self._handle.cancelled


class InProcessExecutor:
    """Default :class:`~envloom.jobs.JobExecutor` (``backends.executor.kind: inprocess``).

    Executor factories are called as ``factory(events=<bus>, **options)``.

    Args:
        max_workers: Thread pool size.
        events: Bus that receives ``job_progress`` events.
    """

    def __init__(self, max_workers: int = 8, *, events: EventBus | None = None) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="envloom-job")
        self._events = events
        self._handles: dict[str, InProcessJobHandle] = {}
        self._lock = threading.Lock()
        self._shutdown = False

    def submit(self, name: str, fn: JobFn) -> InProcessJobHandle:
        """Schedule ``fn`` and return its handle immediately."""
        with self._lock:
            if self._shutdown:
                raise JobFailedError("executor is shut down")
            handle = InProcessJobHandle(make_job_id(), name, self._events)
            self._handles[handle.job_id] = handle
            self._pool.submit(handle._run, fn)
        return handle

    def get(self, job_id: str) -> InProcessJobHandle:
        """The handle of a job submitted to this executor."""
        try:
            return self._handles[job_id]
        except KeyError:
            raise JobFailedError(f"unknown job {job_id!r}") from None

    def jobs(self) -> list[InProcessJobHandle]:
        """Handles of all jobs submitted to this executor, oldest first."""
        return sorted(self._handles.values(), key=lambda h: h.job_id)

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting jobs; without ``wait``, pending jobs are cancelled."""
        with self._lock:
            self._shutdown = True
            if not wait:
                for handle in self._handles.values():
                    handle.cancel()
        self._pool.shutdown(wait=wait)
