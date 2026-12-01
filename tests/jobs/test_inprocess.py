"""In-process job executor (``docs/17`` §2.3, D-28)."""

import threading

import pytest
from pydantic import JsonValue

from envloom.errors import JobFailedError
from envloom.events import AsyncEventBus
from envloom.jobs import InProcessExecutor, JobExecutor, JobHandle, JobReporter, make_job_id
from envloom.schemas.events import Event, JobProgressEvent


class Collect:
    def __init__(self) -> None:
        self.name = "collect"
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)

    def close(self) -> None:
        pass


def test_success_with_progress_and_events() -> None:
    sink = Collect()
    bus = AsyncEventBus([sink])
    ex = InProcessExecutor(2, events=bus)
    assert isinstance(ex, JobExecutor)

    def body(r: JobReporter) -> JsonValue:
        for i in range(3):
            r.progress(i + 1, 3, f"step {i}")
        return {"ok": True}

    handle = ex.submit("demo", body)
    assert isinstance(handle, JobHandle)
    assert handle.wait(5) == {"ok": True}
    assert handle.status() == "succeeded"
    assert handle.progress().done == 3
    statuses = [p.status for p in handle.events()]
    assert statuses[0] == "pending" and statuses[1] == "running" and statuses[-1] == "succeeded"
    ex.shutdown()
    bus.close()
    payloads = [e.payload for e in sink.events if isinstance(e, JobProgressEvent)]
    assert [p.status for p in payloads] == statuses
    assert {p.job_id for p in payloads} == {handle.job_id}
    assert payloads[2].message == "step 0" and payloads[0].name == "demo"
    assert ex.get(handle.job_id) is handle
    assert ex.jobs() == [handle]


def test_failure_raises_job_failed() -> None:
    ex = InProcessExecutor(1)

    def body(r: JobReporter) -> JsonValue:
        raise ValueError("boom")

    handle = ex.submit("bad", body)
    with pytest.raises(JobFailedError, match="boom"):
        handle.wait(5)
    assert handle.status() == "failed"
    ex.shutdown()


def test_cooperative_cancel_while_running() -> None:
    ex = InProcessExecutor(1)
    started = threading.Event()

    def body(r: JobReporter) -> JsonValue:
        started.set()
        while not r.cancelled:
            threading.Event().wait(0.01)
        return "partial"

    handle = ex.submit("long", body)
    started.wait(5)
    handle.cancel()
    with pytest.raises(JobFailedError, match="cancelled"):
        handle.wait(5)
    assert handle.status() == "cancelled"
    ex.shutdown()


def test_cancel_before_start_and_timeout() -> None:
    ex = InProcessExecutor(1)
    release = threading.Event()
    ran: list[str] = []

    def blocker(r: JobReporter) -> JsonValue:
        release.wait(5)
        return None

    def second(r: JobReporter) -> JsonValue:
        ran.append("second")
        return None

    first = ex.submit("block", blocker)
    queued = ex.submit("queued", second)
    with pytest.raises(TimeoutError):
        first.wait(0.05)
    queued.cancel()
    release.set()
    assert first.wait(5) is None
    with pytest.raises(JobFailedError):
        queued.wait(5)
    assert ran == [] and queued.status() == "cancelled"
    ex.shutdown()


def test_failure_after_cancel_counts_as_cancelled() -> None:
    ex = InProcessExecutor(1)
    go = threading.Event()

    def body(r: JobReporter) -> JsonValue:
        go.wait(5)
        raise RuntimeError("interrupted")

    handle = ex.submit("x", body)
    handle.cancel()
    go.set()
    with pytest.raises(JobFailedError):
        handle.wait(5)
    assert handle.status() in {"cancelled"}
    ex.shutdown()


def test_shutdown_without_wait_cancels_pending() -> None:
    ex = InProcessExecutor(1)
    release = threading.Event()
    first = ex.submit("block", lambda r: release.wait(5))
    pending = ex.submit("pending", lambda r: "never")
    ex.shutdown(wait=False)
    release.set()
    with pytest.raises(JobFailedError):
        pending.wait(5)
    with pytest.raises(JobFailedError):
        first.wait(5)  # cancellation was requested while it ran
    with pytest.raises(JobFailedError, match="shut down"):
        ex.submit("late", lambda r: None)
    with pytest.raises(JobFailedError, match="unknown job"):
        ex.get("j-nope")


def test_job_ids() -> None:
    assert make_job_id(0, bytes(10)) == "j-" + "0" * 26
    ids = {make_job_id() for _ in range(100)}
    assert len(ids) == 100 and all(i.startswith("j-") for i in ids)
    with pytest.raises(ValueError):
        InProcessExecutor(0)
