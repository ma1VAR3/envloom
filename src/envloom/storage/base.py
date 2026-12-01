"""The :class:`Storage` protocol: blobs and files of a workspace (``docs/17`` §2.1, D-25).

Keys are POSIX-style relative strings (``"repos/r-x/profile.json"``), never host paths.
Content-addressed blobs live under ``blobs/<sha256>`` and are immutable. Small mutable metadata
belongs in the catalog, so implementations do not need atomic rename (object stores are safe).
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

__all__ = ["Storage"]


@runtime_checkable
class Storage(Protocol):
    """Blob and file storage for one workspace: local filesystem or fsspec (S3-compatible)."""

    @property
    def url(self) -> str:
        """Root location, e.g. ``file:///abs/ws`` or ``s3://bucket/prefix`` (no credentials)."""
        ...

    def read_bytes(self, key: str) -> bytes:
        """Return the object at ``key``.

        Raises:
            envloom.errors.StorageKeyError: If ``key`` does not exist.
        """
        ...

    def write_bytes(self, key: str, data: bytes) -> None:
        """Write ``data`` to ``key`` atomically from a reader's point of view (overwrites)."""
        ...

    def exists(self, key: str) -> bool:
        """Whether ``key`` exists."""
        ...

    def delete(self, key: str) -> None:
        """Delete ``key``; deleting a missing key is not an error."""
        ...

    def list_keys(self, prefix: str) -> Iterator[str]:
        """Yield every key under ``prefix`` in sorted order."""
        ...

    def put_blob(self, data: bytes) -> str:
        """Store ``data`` content-addressed (put-if-absent) and return its SHA-256 hex digest."""
        ...

    def get_blob(self, sha256: str) -> bytes:
        """Return the blob with this digest."""
        ...

    def upload_dir(self, local_dir: Path, prefix: str) -> list[str]:
        """Copy every file under ``local_dir`` to ``prefix``; returns the written keys, sorted."""
        ...

    def materialize(self, prefix: str) -> Path:
        """Return a local, read-only directory with the contents of ``prefix``.

        Backed by the local working-set cache (``resources.local_cache_dir``), keyed by content, so
        Docker and Harbor get real directories. Callers must not modify the returned tree.
        """
        ...
