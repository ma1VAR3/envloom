"""Event bus and sinks (``docs/17`` §2.4, D-29).

One typed event stream (``envloom.schemas.events.Event``: session events plus job, gate and cost
events) fans out to all configured sinks. Delivery is asynchronous with a bounded buffer; a failing
sink is logged and never fails the operation. The JSONL session log is the system of record.
"""

from typing import Protocol, runtime_checkable

from envloom.schemas.events import Event

__all__ = ["EventBus", "EventSink"]


@runtime_checkable
class EventSink(Protocol):
    """Receives events. Implementations: JSONL file, Python callback, OpenTelemetry (extra)."""

    name: str

    def emit(self, event: Event) -> None:
        """Handle one event. May raise; the bus isolates failures."""
        ...

    def close(self) -> None:
        """Flush and release resources."""
        ...


@runtime_checkable
class EventBus(Protocol):
    """Assigns sequence numbers and fans events out to sinks without blocking the caller."""

    def publish(self, event: Event) -> None:
        """Queue ``event`` for delivery to every sink."""
        ...

    def add_sink(self, sink: EventSink) -> None:
        """Attach a sink."""
        ...

    def flush(self, timeout_s: float | None = None) -> None:
        """Block until queued events are delivered (or the timeout elapses)."""
        ...

    def close(self) -> None:
        """Flush and close all sinks."""
        ...
