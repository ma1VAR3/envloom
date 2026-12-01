"""Local-filesystem :class:`~envloom.storage.Storage` (the default backend, D-25)."""

import contextlib
import os
import shutil
import tempfile
from pathlib import Path

from envloom.errors import StorageKeyError
from envloom.storage._common import BaseStorage
from envloom.storage.cache import WorkingSetCache
from envloom.storage.keys import check_key

__all__ = ["LocalStorage", "atomic_write_bytes"]

#: Prefix of temporary files written during atomic writes; never listed as keys.
_TMP_PREFIX = ".envloom-tmp-"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (temporary file, ``fsync``, rename; AGENTS.md §5)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=_TMP_PREFIX, dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.chmod(0o644)
        tmp.replace(path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


class LocalStorage(BaseStorage):
    """Stores keys as files under ``root``.

    Writes are atomic (temporary file, ``fsync``, rename), so concurrent readers in other processes
    see either the old or the new content, never a partial file.

    Args:
        root: Workspace directory (created if missing).
        local_cache: Working-set cache used by :meth:`materialize`.
    """

    def __init__(self, root: Path, *, local_cache: WorkingSetCache | None = None) -> None:
        super().__init__(local_cache)
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def url(self) -> str:
        """``file://`` URL of the root."""
        return self.root.as_uri()

    def local_path(self, key: str) -> Path:
        """Host path of ``key``, for components that need append access (e.g. JSONL logs).

        Only local backends offer this; code must not depend on it for correctness.
        """
        return self.root / check_key(key)

    def read_bytes(self, key: str) -> bytes:
        """Return the file at ``key``."""
        path = self.local_path(key)
        try:
            return path.read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise StorageKeyError(f"no such key {key!r} in {self.url}") from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Write atomically: temporary file in the same directory, ``fsync``, rename."""
        atomic_write_bytes(self.local_path(key), data)

    def exists(self, key: str) -> bool:
        """Whether ``key`` is an existing file."""
        return self.local_path(key).is_file()

    def delete(self, key: str) -> None:
        """Delete the file at ``key`` (missing keys are ignored); empty parents are kept."""
        with contextlib.suppress(FileNotFoundError):
            self.local_path(key).unlink()

    def _listing(self, prefix: str) -> list[tuple[str, str]]:
        # Walk only the deepest directory the prefix fully names, then filter by string prefix.
        head = prefix.rsplit("/", 1)[0] if "/" in prefix else ""
        start = self.root / head if head else self.root
        if not start.is_dir():
            return []
        out = []
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames.sort()
            for name in filenames:
                if name.startswith(_TMP_PREFIX):
                    continue
                path = Path(dirpath) / name
                key = path.relative_to(self.root).as_posix()
                if not key.startswith(prefix) or path.is_symlink():
                    continue
                st = path.stat()
                out.append((key, f"{st.st_size}:{st.st_mtime_ns}"))
        out.sort()
        return out

    def _download(self, key: str, dst: Path) -> None:
        shutil.copyfile(self.local_path(key), dst)
