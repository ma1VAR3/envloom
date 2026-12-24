"""A session's event log and snapshots in workspace storage (``docs/09`` §6, ``docs/17`` §2.1).

Layout under ``sessions/<session_id>/`` [DEFAULT]:

* ``events/<first_seq:012d>.jsonl`` — **segments** of the append-only log. Every public session
  call that produced events writes exactly one new segment, in one whole-object put, before it
  returns. Segments are write-once keys, so the log works on object stores without rename or
  append (E-22), and a crash loses at most the call that was in progress (its result never reached
  the caller). Lines are canonical JSON (:func:`~envloom.events.sinks.encode_event`).
* ``snapshots/<next_seq:012d>.json`` — write-once snapshots: the state after every event with
  ``seq < next_seq``.

Resuming reads the latest snapshot and the segments after it; replaying reads all segments.
"""

import logging
from collections.abc import Iterator, Sequence

from pydantic import JsonValue

from envloom.errors import SessionError
from envloom.events.sinks import encode_event, iter_events
from envloom.ids import canonical_json
from envloom.schemas.events import Event
from envloom.storage.base import Storage

__all__ = [
    "SessionLog",
    "events_prefix",
    "iter_session_events",
    "latest_snapshot",
    "session_prefix",
    "snapshot_key",
]

_log = logging.getLogger(__name__)
_WIDTH = 12


def session_prefix(session_id: str) -> str:
    """Storage prefix of a session (``sessions/<session_id>/``)."""
    return f"sessions/{session_id}/"


def events_prefix(session_id: str) -> str:
    """Storage prefix of a session's log segments."""
    return f"{session_prefix(session_id)}events/"


def snapshot_key(session_id: str, next_seq: int) -> str:
    """Storage key of the snapshot taken before event ``next_seq``."""
    return f"{session_prefix(session_id)}snapshots/{next_seq:0{_WIDTH}d}.json"


def _segment_key(session_id: str, first_seq: int) -> str:
    return f"{events_prefix(session_id)}{first_seq:0{_WIDTH}d}.jsonl"


def iter_session_events(
    storage: Storage, session_id: str, *, start_seq: int = 0
) -> Iterator[Event]:
    """Every logged event with ``seq >= start_seq``, in order.

    Raises:
        SessionError: If the segments are not one contiguous sequence (a corrupted log).
    """
    keys = [k for k in sorted(storage.list_keys(events_prefix(session_id))) if k.endswith(".jsonl")]
    firsts = [int(k.rsplit("/", 1)[1].split(".", 1)[0]) for k in keys]
    expected = 0
    for i, key in enumerate(keys):
        first = firsts[i]
        if first != expected:
            raise SessionError(f"event log of {session_id} has a gap: {key} after seq {expected}")
        if i + 1 < len(keys) and firsts[i + 1] <= start_seq:
            expected = firsts[i + 1]  # wholly before start_seq: skip without downloading
            continue
        for event in iter_events(storage.read_bytes(key)):
            if event.seq != expected:
                raise SessionError(f"event log of {session_id}: seq {event.seq} in {key}")
            expected += 1
            if event.seq >= start_seq:
                yield event


def latest_snapshot(storage: Storage, session_id: str) -> tuple[int, bytes] | None:
    """``(next_seq, body)`` of the newest snapshot, or ``None``."""
    keys = sorted(storage.list_keys(f"{session_prefix(session_id)}snapshots/"))
    keys = [k for k in keys if k.endswith(".json")]
    if not keys:
        return None
    key = keys[-1]
    return int(key.rsplit("/", 1)[1].split(".", 1)[0]), storage.read_bytes(key)


class SessionLog:
    """Buffers a session's events and commits them as write-once segments.

    Not thread-safe: the owning session serializes calls.

    Args:
        storage: Workspace storage.
        session_id: The session.
        next_seq: Sequence number of the next event (the log's length).
    """

    def __init__(self, storage: Storage, session_id: str, next_seq: int) -> None:
        self._storage = storage
        self._session_id = session_id
        self._next_seq = next_seq
        self._buffer: list[Event] = []

    @property
    def next_seq(self) -> int:
        """Sequence number the next appended event gets."""
        return self._next_seq

    @property
    def pending(self) -> Sequence[Event]:
        """Appended events not yet committed."""
        return list(self._buffer)

    def append(self, event: Event) -> Event:
        """Stamp ``event`` with the next ``seq`` and the session ID and buffer it; returns it."""
        stamped = event.model_copy(update={"seq": self._next_seq, "session_id": self._session_id})
        self._next_seq += 1
        self._buffer.append(stamped)
        return stamped

    def commit(self) -> list[Event]:
        """Write buffered events as one new segment; returns them (empty if nothing was buffered).

        Raises:
            SessionError: If the segment key exists (two writers; the lease should prevent this).
        """
        if not self._buffer:
            return []
        events, self._buffer = self._buffer, []
        key = _segment_key(self._session_id, events[0].seq)
        if self._storage.exists(key):
            raise SessionError(
                f"event log segment {key} already exists: another writer appended to this session"
            )
        self._storage.write_bytes(key, b"".join(encode_event(e) for e in events))
        return events

    def write_snapshot(self, body: dict[str, JsonValue]) -> str:
        """Write the snapshot for the current ``next_seq`` (write-once); returns its key."""
        key = snapshot_key(self._session_id, self._next_seq)
        if not self._storage.exists(key):
            self._storage.write_bytes(key, canonical_json(body))
        else:
            _log.debug("snapshot %s already exists", key)
        return key
