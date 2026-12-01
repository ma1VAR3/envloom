""":class:`~envloom.storage.Storage` over any ``fsspec`` filesystem (D-25).

Covers S3-compatible object stores (``s3://bucket/prefix``, ``envloom[s3]``), GCS, Azure and any
other fsspec protocol. Credentials never pass through envloom's config: they come from environment
variables or the filesystem library's standard credential chain (``docs/17`` §2.1).
"""

import contextlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import fsspec

from envloom.errors import StorageKeyError
from envloom.storage._common import BaseStorage
from envloom.storage.cache import WorkingSetCache
from envloom.storage.keys import check_key
from envloom.storage.local import _TMP_PREFIX, atomic_write_bytes

__all__ = ["FsspecStorage"]

_log = logging.getLogger(__name__)

#: Listing fields that identify an object's content, in order of preference.
_FINGERPRINT_FIELDS = ("ETag", "etag", "checksum", "md5Hash", "crc32c", "mtime", "LastModified")


def _strip_userinfo(url: str) -> str:
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]))


class FsspecStorage(BaseStorage):
    """Stores keys as objects under an fsspec URL.

    Args:
        url: Root URL, e.g. ``s3://bucket/ws``, ``gs://bucket/ws``, ``memory://ws``, ``file:///ws``.
        fs: A pre-built filesystem (embedders can configure it themselves); ``url`` then only
            supplies the root path.
        local_cache: Working-set cache used by :meth:`materialize`.
        **options: Filesystem options passed to fsspec, e.g. ``endpoint_url`` for S3-compatible
            stores. Never put credentials here; use the environment.
    """

    def __init__(
        self,
        url: str,
        *,
        fs: Any = None,  # fsspec ships no type information
        local_cache: WorkingSetCache | None = None,
        **options: Any,
    ) -> None:
        super().__init__(local_cache)
        if fs is None:
            fs, root = fsspec.core.url_to_fs(url, **options)
        else:
            root = fs._strip_protocol(url)
        self._fs = fs
        self._root = str(root).rstrip("/")
        self._is_local = "file" in _protocols(fs)
        self._url = _strip_userinfo(fs.unstrip_protocol(self._root))

    @property
    def url(self) -> str:
        """Root URL without credentials."""
        return self._url

    def _path(self, key: str) -> str:
        return f"{self._root}/{check_key(key)}"

    def read_bytes(self, key: str) -> bytes:
        """Return the object at ``key``."""
        try:
            data = self._fs.cat_file(self._path(key))
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise StorageKeyError(f"no such key {key!r} in {self.url}") from None
        return bytes(data)

    def write_bytes(self, key: str, data: bytes) -> None:
        """Write ``data``; object stores replace objects atomically, local files use a rename."""
        path = self._path(key)
        if self._is_local:
            atomic_write_bytes(Path(path), data)
        else:
            self._fs.pipe_file(path, data)
        self._invalidate(path)

    def exists(self, key: str) -> bool:
        """Whether ``key`` is an existing object."""
        path = self._path(key)
        self._invalidate(path)
        return bool(self._fs.isfile(path))

    def delete(self, key: str) -> None:
        """Delete ``key`` (missing keys are ignored)."""
        path = self._path(key)
        with contextlib.suppress(FileNotFoundError):
            self._fs.rm_file(path)
        self._invalidate(path)

    def _invalidate(self, path: str) -> None:
        # Listing caches (e.g. s3fs's dircache) would otherwise hide writes by other processes.
        with contextlib.suppress(Exception):
            self._fs.invalidate_cache(path.rsplit("/", 1)[0])

    def _listing(self, prefix: str) -> list[tuple[str, str]]:
        head = prefix.rsplit("/", 1)[0] if "/" in prefix else ""
        start = f"{self._root}/{head}" if head else self._root
        with contextlib.suppress(Exception):
            self._fs.invalidate_cache(start)
        try:
            found: dict[str, dict[str, Any]] = self._fs.find(start, withdirs=False, detail=True)
        except FileNotFoundError:
            return []
        root = self._fs._strip_protocol(self._root).rstrip("/") + "/"
        out = []
        for path, info in found.items():
            name = self._fs._strip_protocol(path)
            if not name.startswith(root) or info.get("type", "file") != "file":
                continue
            key = name[len(root) :]
            if not key.startswith(prefix) or key.rsplit("/", 1)[-1].startswith(_TMP_PREFIX):
                continue
            out.append((key, _fingerprint(info)))
        out.sort()
        return out

    def _download(self, key: str, dst: Path) -> None:
        self._fs.get_file(self._path(key), str(dst))


def _protocols(fs: Any) -> tuple[str, ...]:
    proto = fs.protocol
    return (proto,) if isinstance(proto, str) else tuple(proto)


def _fingerprint(info: dict[str, Any]) -> str:
    size = info.get("size", info.get("Size", ""))
    for name in _FINGERPRINT_FIELDS:
        if info.get(name) not in (None, ""):
            return f"{size}:{name}:{info[name]}"
    # Last resort for backends without checksums or times (e.g. the in-memory filesystem).
    return f"{size}:created:{info.get('created', '')}"
