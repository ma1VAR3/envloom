"""Background materialization for a session (``docs/07`` §7, ``docs/17`` §6 E-09).

The :class:`Prefetcher` submits one materialization job per variant spec to the workspace's
:class:`~envloom.jobs.JobExecutor` and collects finished results in a thread-safe inbox. Results
change nothing by themselves: the session **ingests** them at the start of its next call and logs
each as ``materialized`` / ``materialize_failed``, which is what makes them visible to the teacher.
The timing of background work therefore never leaks into decisions that replay cannot reproduce.
"""

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pydantic import JsonValue

from envloom.errors import EnvloomError
from envloom.jobs.base import JobReporter
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = ["BuildResult", "Prefetcher"]

_log = logging.getLogger(__name__)


class _Cancellable(Protocol):
    def cancel(self) -> None: ...


@dataclass(frozen=True, slots=True)
class BuildResult:
    """A finished materialization: the task, or the reason it failed."""

    spec: VariantSpec
    task: Task | None
    error: str | None
    duration_s: float


class Prefetcher:
    """Materializes variant specs in the background and hands results back on demand.

    Args:
        ws: The workspace (``ws.materialize`` and ``ws.run_job``).
        materialize: The build function (default ``ws.materialize`` with gates).
    """

    def __init__(
        self,
        ws: "Workspace",
        materialize: Callable[[VariantSpec], Task] | None = None,
    ) -> None:
        self._ws = ws
        self._materialize = materialize or (lambda spec: ws.materialize(spec))
        self._lock = threading.Lock()
        self._done = threading.Condition(self._lock)
        self._pending: dict[str, tuple[VariantSpec, _Cancellable]] = {}
        self._inbox: list[BuildResult] = []
        self._closed = False

    def pending(self) -> list[VariantSpec]:
        """Specs submitted and not yet collected by :meth:`drain`, sorted by variant ID."""
        with self._lock:
            return [spec for _, (spec, _h) in sorted(self._pending.items())]

    def is_pending(self, variant_id: str) -> bool:
        """Whether ``variant_id`` is being built or waiting to be drained."""
        with self._lock:
            return variant_id in self._pending

    def submit(self, spec: VariantSpec) -> bool:
        """Start building ``spec`` unless it is already pending; returns whether a job started."""
        with self._lock:
            if self._closed or spec.variant_id in self._pending:
                return False

        def job(reporter: JobReporter) -> JsonValue:
            started = time.monotonic()
            task: Task | None = None
            error: str | None = None
            try:
                task = self._materialize(spec)
            except EnvloomError as exc:
                error = str(exc)
            except Exception as exc:  # report every failure through the log, never lose it
                _log.exception("materializing %s failed", spec.variant_id)
                error = f"{type(exc).__name__}: {exc}"
            result = BuildResult(spec, task, error, time.monotonic() - started)
            with self._done:
                self._inbox.append(result)
                self._done.notify_all()
            return {"variant_id": spec.variant_id, "task_id": task.task_id if task else None}

        # Register before submitting so a fast job cannot finish before it is pending.
        with self._lock:
            self._pending[spec.variant_id] = (spec, _Placeholder())
        handle = self._ws.run_job(f"materialize {spec.variant_id}", job)
        with self._lock:
            if spec.variant_id in self._pending:
                self._pending[spec.variant_id] = (spec, handle)
        return True

    def wait(self, variant_ids: Sequence[str], timeout_s: float) -> None:
        """Block until every listed variant finished building or ``timeout_s`` elapsed."""
        wanted = set(variant_ids)
        deadline = time.monotonic() + timeout_s

        def finished() -> bool:
            done = {r.spec.variant_id for r in self._inbox}
            return all(v in done or v not in self._pending for v in wanted)

        with self._done:
            while not finished():
                left = deadline - time.monotonic()
                if left <= 0:
                    return
                self._done.wait(left)

    def drain(self) -> list[BuildResult]:
        """Finished results not collected yet, sorted by variant ID (they leave ``pending``)."""
        with self._lock:
            results, self._inbox = self._inbox, []
            for r in results:
                self._pending.pop(r.spec.variant_id, None)
        return sorted(results, key=lambda r: r.spec.variant_id)

    def close(self, *, wait_s: float = 0.0) -> None:
        """Cancel pending jobs (cooperatively) and stop accepting new ones."""
        with self._lock:
            self._closed = True
            handles = [h for _, h in self._pending.values()]
            pending = list(self._pending)
        for handle in handles:
            handle.cancel()
        if wait_s > 0:
            self.wait(pending, wait_s)


class _Placeholder:
    """Stands in for a job handle between registration and submission."""

    def cancel(self) -> None:
        return None
