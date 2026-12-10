"""An in-memory fsspec filesystem that behaves like an object store without rename (E-22).

S3-compatible stores have no atomic rename: a "move" is a server-side copy plus a delete, and
a reader can observe the intermediate state. This filesystem refuses every rename, move and copy
(and records the attempt), so a test passing on it proves that a write path commits with
whole-object puts to final keys only (``docs/17`` §6 E-22).
"""

from typing import Any, ClassVar

from fsspec.implementations.memory import MemoryFileSystem


class RenameAttemptedError(AssertionError):
    """A rename, move or copy was attempted on a store that has none."""


class NoRenameFileSystem(MemoryFileSystem):  # type: ignore[misc]  # fsspec is untyped
    """``MemoryFileSystem`` with its own store and no rename/move/copy."""

    protocol = "norename"
    root_marker = "/"
    store: ClassVar[dict[str, Any]] = {}
    pseudo_dirs: ClassVar[list[str]] = [""]
    attempts: ClassVar[list[str]] = []

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        # MemoryFileSystem only strips its own "memory://" prefix.
        path = path.removeprefix("norename://")
        return str(super()._strip_protocol(path))

    def _refuse(self, op: str, *args: Any) -> None:
        self.attempts.append(f"{op}{args}")
        raise RenameAttemptedError(f"{op} is not available on an object store: {args}")

    def mv(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> None:
        self._refuse("mv", path1, path2)

    def rename(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> None:
        self._refuse("rename", path1, path2)

    def move(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> None:
        self._refuse("move", path1, path2)

    def copy(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> None:
        self._refuse("copy", path1, path2)

    def cp_file(self, path1: Any, path2: Any, **kwargs: Any) -> None:
        self._refuse("cp_file", path1, path2)
