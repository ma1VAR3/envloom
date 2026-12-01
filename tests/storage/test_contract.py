"""Contract tests every :class:`Storage` implementation must pass (``docs/17`` §2.1)."""

import hashlib
import stat
from pathlib import Path

import pytest

from envloom.errors import StorageKeyError
from envloom.storage import InvalidKeyError, Storage


def test_implements_protocol(storage: Storage) -> None:
    assert isinstance(storage, Storage)
    assert "://" in storage.url


def test_roundtrip_overwrite_delete(storage: Storage) -> None:
    assert not storage.exists("a/b.txt")
    with pytest.raises(StorageKeyError):
        storage.read_bytes("a/b.txt")
    storage.write_bytes("a/b.txt", b"one")
    assert storage.exists("a/b.txt")
    assert storage.read_bytes("a/b.txt") == b"one"
    storage.write_bytes("a/b.txt", b"two")
    assert storage.read_bytes("a/b.txt") == b"two"
    storage.delete("a/b.txt")
    storage.delete("a/b.txt")  # deleting a missing key is fine
    assert not storage.exists("a/b.txt")


def test_directories_are_not_keys(storage: Storage) -> None:
    storage.write_bytes("d/x.txt", b"x")
    assert not storage.exists("d")
    with pytest.raises(StorageKeyError):
        storage.read_bytes("d")


def test_list_keys_sorted_with_string_prefix(storage: Storage) -> None:
    for key in ["repos/r-b/p.json", "repos/r-a/x/y.txt", "repos/r-ab/z", "tasks/t-1/f", "top"]:
        storage.write_bytes(key, key.encode())
    assert list(storage.list_keys("repos/r-a/")) == ["repos/r-a/x/y.txt"]
    assert list(storage.list_keys("repos/r-a")) == ["repos/r-a/x/y.txt", "repos/r-ab/z"]
    assert list(storage.list_keys("")) == sorted(
        ["repos/r-a/x/y.txt", "repos/r-ab/z", "repos/r-b/p.json", "tasks/t-1/f", "top"]
    )
    assert list(storage.list_keys("missing/")) == []


@pytest.mark.parametrize("key", ["", "/abs", "a/../b", "a//b", "a/./b", "dir/", "a\\b", ".."])
def test_invalid_keys_are_rejected(storage: Storage, key: str) -> None:
    with pytest.raises(InvalidKeyError):
        storage.write_bytes(key, b"x")


def test_blobs_are_content_addressed_and_put_if_absent(storage: Storage) -> None:
    digest = storage.put_blob(b"payload")
    assert digest == hashlib.sha256(b"payload").hexdigest()
    assert storage.put_blob(b"payload") == digest
    assert storage.get_blob(digest) == b"payload"
    assert list(storage.list_keys("blobs/")) == [f"blobs/{digest}"]
    with pytest.raises(ValueError, match="SHA-256"):
        storage.get_blob("not-a-digest")
    with pytest.raises(StorageKeyError):
        storage.get_blob("0" * 64)


def test_upload_dir(storage: Storage, tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "m.py").write_text("x = 1\n")
    (src / "README.md").write_text("hi")
    (src / "link").symlink_to(src / "README.md")
    keys = storage.upload_dir(src, "repos/r-x/fork/")
    assert keys == ["repos/r-x/fork/README.md", "repos/r-x/fork/pkg/m.py"]
    assert storage.read_bytes("repos/r-x/fork/pkg/m.py") == b"x = 1\n"


def test_materialize_is_readonly_cached_and_tracks_changes(storage: Storage) -> None:
    storage.write_bytes("tasks/t-1/instruction.md", b"fix it")
    storage.write_bytes("tasks/t-1/tests/test.sh", b"#!/bin/bash\nexit 0\n")
    storage.write_bytes("tasks/t-10/other", b"not included")
    path = storage.materialize("tasks/t-1")
    files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
    assert files == ["instruction.md", "tests/test.sh"]
    assert (path / "instruction.md").read_bytes() == b"fix it"
    mode = (path / "tests" / "test.sh").stat().st_mode
    assert mode & stat.S_IXUSR and not mode & stat.S_IWUSR
    assert not (path / "instruction.md").stat().st_mode & stat.S_IWUSR
    assert storage.materialize("tasks/t-1/") == path  # unchanged content: cache hit
    storage.write_bytes("tasks/t-1/instruction.md", b"fix it now")
    changed = storage.materialize("tasks/t-1")
    assert changed != path
    assert (changed / "instruction.md").read_bytes() == b"fix it now"


def test_materialize_missing_prefix_is_empty_dir(storage: Storage) -> None:
    path = storage.materialize("nothing/here")
    assert path.is_dir()
    assert list(path.iterdir()) == []
