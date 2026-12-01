"""Local working-set cache for storage-backed workspaces (``docs/17`` §2.1, D-25).

Docker and Harbor need real directories, so :meth:`Storage.materialize` copies a prefix into a
local directory. Entries are keyed by a fingerprint of the prefix's contents, so an unchanged
prefix is served without downloading anything again, and the cache is bounded by evicting the least
recently used entries (``resources.local_cache_max_gb``).

Layout under the cache root::

    working-set/entries/<key>/     # the materialized tree (files read-only)
    working-set/meta/<key>.json    # {"size_bytes": int}; its mtime is the last-use time
    working-set/staging/           # partially written entries (renamed into place when complete)

Creation is atomic (stage, then rename), so concurrent processes sharing a cache never see a
half-written entry. Eviction may remove an entry another *process* still uses; size the cache so
that a working set fits comfortably.
"""

import contextlib
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Self

from envloom.config.models import ResourcesConfig

__all__ = ["WorkingSetCache", "seal_tree"]

_log = logging.getLogger(__name__)
_GIB = 1024**3


def seal_tree(root: Path) -> int:
    """Make every file under ``root`` read-only and return the total size in bytes.

    Object stores do not keep file modes, so modes are normalized (``docs/09`` §3): files that start
    with a ``#!`` shebang become ``0o555``, all other files ``0o444``. Directories stay writable by
    the owner so the cache can delete them.
    """
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        total += path.stat().st_size
        with path.open("rb") as fh:
            executable = fh.read(2) == b"#!"
        path.chmod(0o555 if executable else 0o444)
    return total


def _force_remove(path: Path) -> None:
    def _retry(func: Callable[..., object], p: str, _exc: object) -> None:
        # Read-only files cannot be removed on some platforms; make them writable and retry.
        Path(p).chmod(stat.S_IWRITE | stat.S_IREAD)
        func(p)

    if not path.exists():
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_retry)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(path, onerror=_retry)


class WorkingSetCache:
    """A size-bounded, LRU-evicted directory cache keyed by content fingerprints.

    Args:
        root: Cache root directory (created if missing).
        max_bytes: Upper bound on the total size of cached entries.
    """

    def __init__(self, root: Path, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.root = root.expanduser().resolve()
        self.max_bytes = max_bytes
        self._entries = self.root / "working-set" / "entries"
        self._meta = self.root / "working-set" / "meta"
        self._staging = self.root / "working-set" / "staging"
        for d in (self._entries, self._meta, self._staging):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, resources: ResourcesConfig) -> Self:
        """Build the cache from ``resources.local_cache_dir`` and ``local_cache_max_gb``."""
        return cls(
            Path(resources.local_cache_dir), max(1, int(resources.local_cache_max_gb * _GIB))
        )

    def scratch_dir(self, prefix: str = "scratch-") -> Path:
        """Create and return a fresh private directory next to the cache (callers delete it)."""
        scratch = self.root / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))

    def get_or_create(self, key: str, fill: Callable[[Path], object]) -> Path:
        """Return the entry for ``key``, calling ``fill(staging_dir)`` to create it on a miss.

        ``fill`` writes the tree into the (empty) directory it receives. The finished tree is
        sealed read-only and renamed into place atomically.
        """
        if not key.isalnum():
            raise ValueError(f"cache key must be alphanumeric, got {key!r}")
        entry = self._entries / key
        meta = self._meta / f"{key}.json"
        if entry.is_dir() and meta.is_file():
            self._touch(meta)
            return entry
        staging = Path(tempfile.mkdtemp(prefix=f"{key[:16]}-", dir=self._staging))
        try:
            fill(staging)
            size = seal_tree(staging)
            try:
                staging.rename(entry)
            except OSError:
                # Another thread or process created the entry first; keep theirs.
                if not entry.is_dir():
                    raise
                _force_remove(staging)
            self._write_meta(meta, size)
        except BaseException:
            _force_remove(staging)
            raise
        self._evict(keep=key)
        return entry

    def size_bytes(self) -> int:
        """Total recorded size of all entries."""
        return sum(size for _, _, size in self._scan())

    def clear(self) -> None:
        """Remove every entry."""
        with self._lock:
            for key, _, _ in self._scan():
                self._remove(key)

    # --- internals ---
    def _touch(self, meta: Path) -> None:
        with contextlib.suppress(OSError):
            os.utime(meta)

    def _write_meta(self, meta: Path, size: int) -> None:
        tmp = meta.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"size_bytes": size}), encoding="utf-8")
        tmp.replace(meta)

    def _scan(self) -> list[tuple[str, float, int]]:
        out = []
        for meta in self._meta.glob("*.json"):
            try:
                size = int(json.loads(meta.read_text(encoding="utf-8"))["size_bytes"])
                out.append((meta.stem, meta.stat().st_mtime, size))
            except (OSError, ValueError, KeyError):
                continue
        return out

    def _remove(self, key: str) -> None:
        with contextlib.suppress(FileNotFoundError):
            (self._meta / f"{key}.json").unlink()
        _force_remove(self._entries / key)

    def _evict(self, keep: str) -> None:
        with self._lock:
            entries = self._scan()
            total = sum(size for _, _, size in entries)
            # Oldest first; ties broken by key so eviction order is deterministic.
            for key, _, size in sorted(entries, key=lambda e: (e[1], e[0])):
                if total <= self.max_bytes:
                    break
                if key == keep:
                    continue
                _log.debug("evicting working-set entry %s (%d bytes)", key, size)
                self._remove(key)
                total -= size
