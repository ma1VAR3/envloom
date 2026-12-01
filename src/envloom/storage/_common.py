"""Behavior shared by the in-tree :class:`~envloom.storage.Storage` implementations."""

import hashlib
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from envloom.config.models import ResourcesConfig
from envloom.ids import canonical_json, sha256_hex
from envloom.storage.cache import WorkingSetCache
from envloom.storage.keys import BLOB_PREFIX, check_key, check_prefix

__all__ = ["BaseStorage"]

_log = logging.getLogger(__name__)


class BaseStorage(ABC):
    """Implements blobs, directory upload and :meth:`materialize` on top of a few primitives.

    Subclasses provide object primitives plus :meth:`_listing`, which returns each key under a
    prefix with a cheap *fingerprint* (size plus the backend's checksum, ETag or modification time).
    :meth:`materialize` keys the working-set cache by these fingerprints, so an unchanged prefix is
    served from the cache without reading the objects.
    """

    def __init__(self, local_cache: WorkingSetCache | None = None) -> None:
        self._local_cache = local_cache

    # --- primitives implemented by subclasses ---
    @property
    @abstractmethod
    def url(self) -> str:
        """Root location without credentials."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Return the object at ``key``."""

    @abstractmethod
    def write_bytes(self, key: str, data: bytes) -> None:
        """Write ``data`` to ``key`` (atomic for readers)."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Whether ``key`` exists."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete ``key`` if present."""

    @abstractmethod
    def _listing(self, prefix: str) -> list[tuple[str, str]]:
        """``(key, fingerprint)`` for every key starting with ``prefix``, sorted by key."""

    @abstractmethod
    def _download(self, key: str, dst: Path) -> None:
        """Copy the object at ``key`` to the local file ``dst`` (parent exists)."""

    # --- shared behavior ---
    @property
    def local_cache(self) -> WorkingSetCache:
        """The working-set cache (created from default ``resources`` settings on first use)."""
        if self._local_cache is None:
            self._local_cache = WorkingSetCache.from_config(ResourcesConfig())
        return self._local_cache

    def list_keys(self, prefix: str) -> Iterator[str]:
        """Yield every key under ``prefix`` in sorted order."""
        for key, _ in self._listing(check_prefix(prefix)):
            yield key

    def put_blob(self, data: bytes) -> str:
        """Store ``data`` content-addressed (put-if-absent) and return its SHA-256 digest."""
        digest = hashlib.sha256(data).hexdigest()
        key = f"{BLOB_PREFIX}{digest}"
        if not self.exists(key):
            self.write_bytes(key, data)
        return digest

    def get_blob(self, sha256: str) -> bytes:
        """Return the blob with this digest."""
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise ValueError(f"not a SHA-256 hex digest: {sha256!r}")
        return self.read_bytes(f"{BLOB_PREFIX}{sha256}")

    def upload_dir(self, local_dir: Path, prefix: str) -> list[str]:
        """Copy every regular file under ``local_dir`` to ``prefix``; returns the keys, sorted.

        Symlinks are skipped: object stores cannot represent them, and following them could leak
        files from outside ``local_dir``.
        """
        base = prefix.rstrip("/")
        keys = []
        root = local_dir.resolve()
        for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            key = check_key(f"{base}/{rel}" if base else rel)
            self.write_bytes(key, path.read_bytes())
            keys.append(key)
        return keys

    def materialize(self, prefix: str) -> Path:
        """Return a local, read-only directory with the contents of ``prefix``.

        ``prefix`` names a "directory": a trailing ``/`` is implied. The result is shared by all
        callers with the same content and must not be modified.
        """
        base = prefix.rstrip("/")
        dir_prefix = f"{base}/" if base else ""
        listing = self._listing(check_prefix(dir_prefix))
        files = [(key[len(dir_prefix) :], fp) for key, fp in listing]
        cache_key = sha256_hex(
            canonical_json({"url": self.url, "prefix": dir_prefix, "files": files})
        )

        def fill(dst: Path) -> None:
            for key, _ in listing:
                target = dst / key[len(dir_prefix) :]
                target.parent.mkdir(parents=True, exist_ok=True)
                self._download(key, target)

        path = self.local_cache.get_or_create(cache_key, fill)
        _log.debug("materialized %s/%s (%d files) at %s", self.url, base, len(files), path)
        return path
