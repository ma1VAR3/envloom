"""Asynchronous event bus (``docs/17`` §2.4, D-29).

The bus stamps every published event with the next sequence number and hands it to a background
thread that delivers it to each sink in order. Publishers never wait for sinks, except when the
bounded buffer is full and the overflow policy is ``"block"`` (back-pressure instead of losing
events). A sink that raises is logged and counted; other sinks and the publisher are unaffected.

One bus is one writer: its ``seq`` is monotonic for that bus only (``docs/02`` §2). Sessions own
their own bus so their event log has its own sequence.
"""

import logging
import queue
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal, TypeVar, cast

from pydantic import BaseModel

from envloom.errors import EnvloomError
from envloom.events.base import EventSink
from envloom.schemas.events import Event

__all__ = ["AsyncEventBus", "EventBusClosedError", "OverflowPolicy", "new_event"]

_log = logging.getLogger(__name__)

OverflowPolicy = Literal["block", "drop"]
_E = TypeVar("_E", bound=BaseModel)
_STOP = object()


class EventBusClosedError(EnvloomError):
    """An event was published after the bus was closed."""


def new_event(event_cls: type[_E], payload: BaseModel, *, worker: str | None = None) -> _E:
    """Build an event of ``event_cls`` stamped with the current UTC time and ``seq=0``.

    The bus assigns the real sequence number on :meth:`AsyncEventBus.publish`. Timestamps are
    observability data; no decision or artifact depends on them (``docs/09``).
    """
    return event_cls.model_validate(
        {"seq": 0, "ts": datetime.now(UTC), "worker": worker, "payload": payload}
    )


class AsyncEventBus:
    """Default :class:`~envloom.events.EventBus`: one background delivery thread per bus.

    Args:
        sinks: Initial sinks.
        maxsize: Capacity of the buffer between publishers and the delivery thread.
        overflow: ``"block"`` (default) makes publishers wait when the buffer is full, so the
            JSONL system-of-record log never loses events; ``"drop"`` discards and counts them.
        start_seq: First sequence number (e.g. the next ``seq`` of a resumed event log).
        name: Thread name, for debugging.
    """

    def __init__(
        self,
        sinks: Iterable[EventSink] = (),
        *,
        maxsize: int = 10_000,
        overflow: OverflowPolicy = "block",
        start_seq: int = 0,
        name: str = "envloom-events",
    ) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        if start_seq < 0:
            raise ValueError("start_seq must be >= 0")
        self._sinks: list[EventSink] = list(sinks)
        self._queue: queue.Queue[object] = queue.Queue(maxsize=maxsize)
        self._overflow = overflow
        self._next_seq = start_seq
        self._publish_lock = threading.Lock()
        self._cond = threading.Condition()
        self._queued = 0
        self._delivered = 0
        self._closed = False
        self.dropped = 0
        """Events discarded because the buffer was full (``overflow="drop"`` only)."""
        self.failures: dict[str, int] = {}
        """Exceptions raised per sink name."""
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    @property
    def next_seq(self) -> int:
        """Sequence number the next published event will get."""
        return self._next_seq

    @property
    def sinks(self) -> list[EventSink]:
        """A copy of the attached sinks."""
        return list(self._sinks)

    def add_sink(self, sink: EventSink) -> None:
        """Attach a sink; it receives every event delivered from now on (including queued ones)."""
        with self._publish_lock:
            # Copy-on-write so the delivery thread can iterate without locking.
            self._sinks = [*self._sinks, sink]

    def remove_sink(self, sink: EventSink) -> None:
        """Detach a sink (without closing it)."""
        with self._publish_lock:
            self._sinks = [s for s in self._sinks if s is not sink]

    def publish(self, event: Event) -> None:
        """Stamp ``event`` with the next ``seq`` and queue it for delivery.

        Raises:
            EventBusClosedError: If the bus is closed.
        """
        with self._publish_lock:
            if self._closed:
                raise EventBusClosedError("cannot publish: the event bus is closed")
            stamped = event.model_copy(update={"seq": self._next_seq})
            self._next_seq += 1
            if self._overflow == "drop":
                try:
                    self._queue.put_nowait(stamped)
                except queue.Full:
                    self.dropped += 1
                    _log.warning("event buffer full; dropped %s seq=%d", event.type, stamped.seq)
                    return
            else:
                self._queue.put(stamped)
            with self._cond:
                self._queued += 1

    def flush(self, timeout_s: float | None = None) -> None:
        """Block until every queued event has been delivered or ``timeout_s`` elapses."""
        with self._cond:
            target = self._queued
            self._cond.wait_for(lambda: self._delivered >= target, timeout=timeout_s)

    def close(self) -> None:
        """Deliver pending events, stop the delivery thread and close every sink (idempotent)."""
        with self._publish_lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(_STOP)
        self._thread.join()
        for sink in self._sinks:
            try:
                sink.close()
            except Exception:
                _log.exception("event sink %r failed to close", getattr(sink, "name", sink))

    def __enter__(self) -> "AsyncEventBus":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            event = cast(Event, item)  # only events and the stop marker are queued
            for sink in self._sinks:
                try:
                    sink.emit(event)
                except Exception:
                    name = getattr(sink, "name", type(sink).__name__)
                    self.failures[name] = self.failures.get(name, 0) + 1
                    _log.exception("event sink %r failed on seq=%d", name, event.seq)
            with self._cond:
                self._delivered += 1
                self._cond.notify_all()
