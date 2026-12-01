"""In-tree event sinks: JSONL log and Python callbacks (``docs/17`` §2.4, D-29)."""

import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import IO, cast

from envloom.errors import ConfigError
from envloom.ids import canonical_json
from envloom.schemas.events import EVENT_ADAPTER, Event
from envloom.storage.base import Storage

__all__ = ["CallbackSink", "EventCallback", "JsonlSink", "encode_event", "iter_events"]

_log = logging.getLogger(__name__)

EventCallback = Callable[[Event], None]


def encode_event(event: Event) -> bytes:
    """One JSONL line for ``event``: canonical JSON (sorted keys) plus a newline."""
    return canonical_json(event.model_dump(mode="json")) + b"\n"


def iter_events(data: bytes) -> Iterator[Event]:
    """Parse JSONL event-log bytes (blank lines are skipped)."""
    for line in data.splitlines():
        if line.strip():
            yield EVENT_ADAPTER.validate_json(line)


class JsonlSink:
    """Append-only JSONL event log, the system of record for replay (``docs/02`` §4.7).

    Writes to a local file, or to a key in :class:`~envloom.storage.Storage`. Local storages are
    appended to in place. Object stores cannot append, so the sink keeps a local spool file and
    uploads the whole log every ``upload_every`` events and on :meth:`close`.

    Args:
        path: Local file to append to.
        storage: Storage to write to (with ``key``) instead of ``path``.
        key: Storage key of the log, e.g. ``sessions/<id>/events.jsonl``.
        fsync: ``fsync`` after every event (durable, slower).
        upload_every: Upload interval in events for spooled (object-store) logs.
        name: Sink name used in logs and failure counters.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        storage: Storage | None = None,
        key: str | None = None,
        fsync: bool = False,
        upload_every: int = 100,
        name: str = "jsonl",
    ) -> None:
        if (path is None) == (storage is None):
            raise ConfigError("JsonlSink needs exactly one of 'path' or 'storage' (with 'key')")
        if storage is not None and not key:
            raise ConfigError("JsonlSink with a storage needs a 'key'")
        self.name = name
        self._fsync = fsync
        self._upload_every = max(1, upload_every)
        self._lock = threading.Lock()
        self._storage: Storage | None = None
        self._key = key
        self._pending = 0
        self._spool_dir: Path | None = None
        local = _local_path(storage, key) if storage is not None and key else None
        if path is not None or local is not None:
            self._path = Path(path) if path is not None else local
        else:
            # Object store: spool locally, seeded with any existing log so we only append.
            assert storage is not None and key is not None
            self._storage = storage
            self._spool_dir = Path(tempfile.mkdtemp(prefix="envloom-jsonl-"))
            self._path = self._spool_dir / "events.jsonl"
            if storage.exists(key):
                self._path.write_bytes(storage.read_bytes(key))
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[bytes] | None = self._path.open("ab")

    @property
    def path(self) -> Path:
        """Local file being appended to (the spool file for object stores)."""
        assert self._path is not None
        return self._path

    def emit(self, event: Event) -> None:
        """Append one line."""
        with self._lock:
            if self._fh is None:
                raise ConfigError(f"JSONL sink {self.name!r} is closed")
            self._fh.write(encode_event(event))
            self._fh.flush()
            if self._fsync:
                os.fsync(self._fh.fileno())
            self._pending += 1
            if self._storage is not None and self._pending >= self._upload_every:
                self._upload()

    def close(self) -> None:
        """Flush, upload (object stores) and close the file (idempotent)."""
        with self._lock:
            if self._fh is None:
                return
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            self._fh = None
            if self._storage is not None:
                self._upload()
            if self._spool_dir is not None:
                shutil.rmtree(self._spool_dir, ignore_errors=True)

    def _upload(self) -> None:
        assert self._storage is not None and self._key is not None and self._path is not None
        self._storage.write_bytes(self._key, self._path.read_bytes())
        self._pending = 0


def _local_path(storage: Storage, key: str) -> Path | None:
    # LocalStorage exposes host paths so logs can be appended in place; others cannot.
    local_path = getattr(storage, "local_path", None)
    if callable(local_path):
        result = local_path(key)
        if isinstance(result, Path):
            return result
    return None


class CallbackSink:
    """Calls Python functions for every event (``backends.sinks: [{kind: callback}]``).

    Embedders subscribe at run time (``ws.subscribe(fn)``) or name a function in config
    (``options: {target: "pkg.module:fn"}``). Each callback is isolated: one that raises is logged
    and the others still run.

    Args:
        target: A callback or a ``module:attr`` import path.
        types: Only deliver events whose ``type`` is listed (default: all).
        name: Sink name.
    """

    def __init__(
        self,
        target: EventCallback | str | None = None,
        *,
        types: Sequence[str] | None = None,
        name: str = "callback",
    ) -> None:
        self.name = name
        self._types = frozenset(types) if types is not None else None
        self._callbacks: list[EventCallback] = []
        self._lock = threading.Lock()
        if isinstance(target, str):
            from envloom.plugins import load_object  # local import: plugins imports this module

            obj = load_object(target)
            if not callable(obj):
                raise ConfigError(f"callback {target!r} is not callable")
            self.subscribe(cast(EventCallback, obj))
        elif target is not None:
            self.subscribe(target)

    def subscribe(self, fn: EventCallback) -> Callable[[], None]:
        """Add a callback; returns a function that removes it again."""
        with self._lock:
            self._callbacks = [*self._callbacks, fn]

        def unsubscribe() -> None:
            with self._lock:
                self._callbacks = [c for c in self._callbacks if c is not fn]

        return unsubscribe

    def emit(self, event: Event) -> None:
        """Call every subscribed callback."""
        if self._types is not None and event.type not in self._types:
            return
        for fn in self._callbacks:
            try:
                fn(event)
            except Exception:
                _log.exception("event callback %r failed on %s", fn, event.type)

    def close(self) -> None:
        """Drop all callbacks."""
        with self._lock:
            self._callbacks = []
