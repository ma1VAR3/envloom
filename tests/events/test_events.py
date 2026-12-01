"""Event bus, sinks and the new event types (``docs/17`` §2.4)."""

import threading
import uuid
from pathlib import Path

import pytest

from envloom.errors import ConfigError
from envloom.events import (
    AsyncEventBus,
    CallbackSink,
    EventBusClosedError,
    EventSink,
    JsonlSink,
    encode_event,
    iter_events,
    new_event,
)
from envloom.schemas.events import (
    EVENT_ADAPTER,
    Event,
    GateResultEvent,
    GateResultPayload,
    JobProgressEvent,
    JobProgressPayload,
    LLMCostEvent,
    LLMCostPayload,
    NoteEvent,
    NotePayload,
)
from envloom.schemas.task import GateResult
from envloom.storage import FsspecStorage, LocalStorage

COLLECTED: list[Event] = []


def collect(event: Event) -> None:
    """Module-level callback used through a ``module:attr`` path."""
    COLLECTED.append(event)


def note(text: str) -> NoteEvent:
    return new_event(NoteEvent, NotePayload(text=text))


def texts(events: list[Event]) -> list[str]:
    return [e.payload.text for e in events if isinstance(e, NoteEvent)]


class ListSink:
    def __init__(self, name: str = "list") -> None:
        self.name = name
        self.events: list[Event] = []
        self.closed = False

    def emit(self, event: Event) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


class FailingSink(ListSink):
    def emit(self, event: Event) -> None:
        raise RuntimeError("sink down")

    def close(self) -> None:
        raise RuntimeError("cannot close")


def test_bus_assigns_monotonic_seq_and_isolates_failures() -> None:
    good, bad = ListSink(), FailingSink("bad")
    assert isinstance(good, EventSink)
    bus = AsyncEventBus([bad, good], start_seq=10)

    def publish_many() -> None:
        for _ in range(50):
            bus.publish(note("x"))

    threads = [threading.Thread(target=publish_many) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bus.flush(timeout_s=5)
    assert [e.seq for e in good.events] == list(range(10, 210))
    assert bus.failures == {"bad": 200}
    assert bus.next_seq == 210
    bus.close()
    bus.close()
    assert good.closed
    with pytest.raises(EventBusClosedError):
        bus.publish(note("late"))


def test_bus_add_and_remove_sinks() -> None:
    first, second = ListSink("a"), ListSink("b")
    with AsyncEventBus([first]) as bus:
        bus.publish(note("1"))
        bus.flush(5)
        bus.add_sink(second)
        bus.publish(note("2"))
        bus.flush(5)
        bus.remove_sink(first)
        bus.publish(note("3"))
        bus.flush(5)
        assert texts(first.events) == ["1", "2"]
        assert [e.seq for e in second.events] == [1, 2]
        assert len(bus.sinks) == 1


def test_bus_drop_policy_counts_dropped_events() -> None:
    gate = threading.Event()

    class SlowSink(ListSink):
        def emit(self, event: Event) -> None:
            gate.wait(5)
            super().emit(event)

    slow = SlowSink()
    bus = AsyncEventBus([slow], maxsize=1, overflow="drop")
    for i in range(20):
        bus.publish(note(str(i)))
    assert bus.dropped > 0
    gate.set()
    bus.close()
    assert len(slow.events) + bus.dropped == 20


def test_bus_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        AsyncEventBus(maxsize=0)
    with pytest.raises(ValueError):
        AsyncEventBus(start_seq=-1)


def test_new_event_types_roundtrip() -> None:
    events: list[Event] = [
        new_event(
            JobProgressEvent,
            JobProgressPayload(job_id="j-1", name="onboard", status="running", done=1, total=3),
        ),
        new_event(
            GateResultEvent,
            GateResultPayload(
                task_id="t-" + "a" * 16, family="bugfix", result=GateResult(name="nop", passed=True)
            ),
        ),
        new_event(
            LLMCostEvent,
            LLMCostPayload(
                provider="openrouter",
                model="m",
                role="naturalize",
                tier=1,
                cache_key="k",
                from_cache=False,
                cost_usd=0.01,
                total_cost_usd=0.01,
            ),
        ),
    ]
    for event in events:
        assert EVENT_ADAPTER.validate_json(encode_event(event)) == event


def test_jsonl_sink_to_local_file(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "events.jsonl"
    with AsyncEventBus([JsonlSink(path, fsync=True)]) as bus:
        for i in range(3):
            bus.publish(note(str(i)))
    data = path.read_bytes()
    assert len(data.splitlines()) == 3
    assert data.startswith(b'{"payload":')  # canonical JSON: sorted keys
    assert [e.seq for e in iter_events(data)] == [0, 1, 2]
    sink = JsonlSink(path)  # re-opening appends instead of truncating
    sink.emit(note("again"))
    sink.close()
    sink.close()
    assert len(list(iter_events(path.read_bytes() + b"\n\n"))) == 4
    with pytest.raises(ConfigError, match="closed"):
        sink.emit(note("closed"))


def test_jsonl_sink_on_local_storage_appends_in_place(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "ws")
    sink = JsonlSink(storage=storage, key="sessions/s-1/events.jsonl")
    assert sink.path == storage.local_path("sessions/s-1/events.jsonl")
    sink.emit(note("a"))
    assert len(storage.read_bytes("sessions/s-1/events.jsonl").splitlines()) == 1
    sink.close()


def test_jsonl_sink_on_object_store_spools_and_uploads() -> None:
    storage = FsspecStorage(f"memory://events-{uuid.uuid4().hex}")
    key = "sessions/s-1/events.jsonl"
    sink = JsonlSink(storage=storage, key=key, upload_every=2)
    sink.emit(note("1"))
    assert not storage.exists(key)
    sink.emit(note("2"))
    assert len(storage.read_bytes(key).splitlines()) == 2
    sink.emit(note("3"))
    spool = sink.path
    sink.close()
    assert len(storage.read_bytes(key).splitlines()) == 3
    assert not spool.exists()
    resumed = JsonlSink(storage=storage, key=key)
    resumed.emit(note("4"))
    resumed.close()
    assert texts(list(iter_events(storage.read_bytes(key)))) == ["1", "2", "3", "4"]


def test_jsonl_sink_argument_validation(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        JsonlSink()
    with pytest.raises(ConfigError):
        JsonlSink(tmp_path / "x", storage=LocalStorage(tmp_path))
    with pytest.raises(ConfigError):
        JsonlSink(storage=LocalStorage(tmp_path))


def test_callback_sink() -> None:
    seen: list[str] = []
    sink = CallbackSink(types=["note"])
    unsubscribe = sink.subscribe(lambda e: seen.append(e.type))

    def broken(_: Event) -> None:
        raise RuntimeError("callback bug")

    sink.subscribe(broken)
    sink.emit(note("x"))
    sink.emit(
        new_event(JobProgressEvent, JobProgressPayload(job_id="j", name="n", status="pending"))
    )
    unsubscribe()
    sink.emit(note("y"))
    assert seen == ["note"]
    sink.close()


def test_callback_sink_from_import_path() -> None:
    COLLECTED.clear()
    sink = CallbackSink("tests.events.test_events:collect")
    sink.emit(note("z"))
    assert len(COLLECTED) == 1
    direct: list[Event] = []
    CallbackSink(direct.append).emit(note("d"))
    assert len(direct) == 1
    with pytest.raises(ConfigError, match="not callable"):
        CallbackSink("tests.events.test_events:COLLECTED")
    with pytest.raises(ConfigError, match="cannot import"):
        CallbackSink("tests.events.nope:collect")
