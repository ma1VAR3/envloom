"""Event bus and sinks (``docs/17`` §2.4, D-29)."""

from envloom.events.base import EventBus, EventSink
from envloom.events.bus import AsyncEventBus, EventBusClosedError, new_event
from envloom.events.sinks import CallbackSink, JsonlSink, encode_event, iter_events

__all__ = [
    "AsyncEventBus",
    "CallbackSink",
    "EventBus",
    "EventBusClosedError",
    "EventSink",
    "JsonlSink",
    "encode_event",
    "iter_events",
    "new_event",
]
