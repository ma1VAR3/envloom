"""Implementation-specific storage behavior: cache, atomic writes, factories."""

import os
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest

from envloom.config.models import ResourcesConfig
from envloom.errors import ConfigError
from envloom.storage import FsspecStorage, LocalStorage, WorkingSetCache
from envloom.storage.factory import (
    fsspec_storage,
    is_local_location,
    local_path_of,
    local_storage,
    s3_storage,
)
from envloom.storage.fsspec_storage import _strip_userinfo
from envloom.storage.keys import check_prefix
from tests.storage.no_rename_fs import NoRenameFileSystem


def test_cache_evicts_least_recently_used(tmp_path: Path) -> None:
    cache = WorkingSetCache(tmp_path, max_bytes=250)
    a = cache.get_or_create("a", lambda d: (d / "f").write_bytes(b"a" * 100))
    cache.get_or_create("b", lambda d: (d / "f").write_bytes(b"b" * 100))
    os.utime(tmp_path / "working-set" / "meta" / "a.json", (1, 1))  # a: oldest
    os.utime(tmp_path / "working-set" / "meta" / "b.json", (2, 2))
    assert cache.get_or_create("a", lambda d: None) == a  # hit refreshes a's last use
    cache.get_or_create("c", lambda d: (d / "f").write_bytes(b"c" * 100))
    remaining = sorted(p.name for p in (tmp_path / "working-set" / "entries").iterdir())
    assert remaining == ["a", "c"]
    assert cache.size_bytes() == 200
    cache.clear()
    assert cache.size_bytes() == 0


def test_cache_keeps_new_entry_even_if_too_large(tmp_path: Path) -> None:
    cache = WorkingSetCache(tmp_path, max_bytes=10)
    path = cache.get_or_create("big", lambda d: (d / "f").write_bytes(b"x" * 100))
    assert path.is_dir()


def test_cache_failed_fill_leaves_nothing(tmp_path: Path) -> None:
    cache = WorkingSetCache(tmp_path, max_bytes=1000)

    def boom(dst: Path) -> None:
        (dst / "partial").write_bytes(b"x")
        raise RuntimeError("download failed")

    with pytest.raises(RuntimeError):
        cache.get_or_create("k", boom)
    assert list((tmp_path / "working-set" / "staging").iterdir()) == []
    assert not (tmp_path / "working-set" / "entries" / "k").exists()


def test_cache_concurrent_creation_yields_one_entry(tmp_path: Path) -> None:
    cache = WorkingSetCache(tmp_path, max_bytes=10**6)
    results: list[Path] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        results.append(cache.get_or_create("same", lambda d: (d / "f").write_bytes(b"x")))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(results)) == 1
    assert list((tmp_path / "working-set" / "staging").iterdir()) == []


def test_cache_rejects_bad_keys_and_sizes(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        WorkingSetCache(tmp_path, max_bytes=0)
    with pytest.raises(ValueError):
        WorkingSetCache(tmp_path, max_bytes=1).get_or_create("../x", lambda d: None)


def test_cache_from_config(tmp_path: Path) -> None:
    cache = WorkingSetCache.from_config(
        ResourcesConfig(local_cache_dir=str(tmp_path / "c"), local_cache_max_gb=0.5)
    )
    assert cache.max_bytes == 512 * 1024**2
    assert cache.root == (tmp_path / "c").resolve()
    scratch = cache.scratch_dir()
    assert scratch.is_dir() and scratch.parent == cache.root / "scratch"


def test_local_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    st = LocalStorage(tmp_path / "ws")
    st.write_bytes("a/b", b"1")
    st.write_bytes("a/b", b"2")
    assert sorted(p.name for p in (tmp_path / "ws" / "a").iterdir()) == ["b"]
    assert st.local_path("a/b") == (tmp_path / "ws" / "a" / "b").resolve()


def test_local_listing_ignores_temp_files_and_symlinks(tmp_path: Path) -> None:
    st = LocalStorage(tmp_path / "ws")
    st.write_bytes("a/real", b"1")
    (tmp_path / "ws" / "a" / ".envloom-tmp-123").write_bytes(b"partial")
    (tmp_path / "ws" / "a" / "link").symlink_to(tmp_path / "ws" / "a" / "real")
    assert list(st.list_keys("")) == ["a/real"]


def test_default_cache_is_created_lazily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    st = LocalStorage(tmp_path / "ws")
    assert st.local_cache.root == (tmp_path / "home" / ".cache" / "envloom").resolve()


def test_urls_never_carry_credentials() -> None:
    assert _strip_userinfo("s3://key:secret@bucket/ws") == "s3://bucket/ws"
    assert _strip_userinfo("s3://bucket/ws") == "s3://bucket/ws"


def test_fsspec_accepts_prebuilt_filesystem(cache: WorkingSetCache) -> None:
    import fsspec

    fs = fsspec.filesystem("memory")
    st = FsspecStorage("memory://prebuilt-x", fs=fs, local_cache=cache)
    st.write_bytes("k", b"v")
    assert fs.cat_file("/prebuilt-x/k") == b"v"


def test_factories(tmp_path: Path, cache: WorkingSetCache) -> None:
    assert isinstance(local_storage(str(tmp_path / "a"), cache), LocalStorage)
    assert isinstance(local_storage((tmp_path / "b").as_uri(), cache), LocalStorage)
    with pytest.raises(ConfigError, match="no options"):
        local_storage(str(tmp_path), cache, endpoint_url="x")
    with pytest.raises(ConfigError, match="local path"):
        local_storage("s3://bucket/x", cache)
    assert isinstance(fsspec_storage("memory://factory-x", cache), FsspecStorage)
    with pytest.raises(ConfigError, match="s3://"):
        s3_storage("gs://bucket/x", cache)
    with pytest.raises(ConfigError, match="unsupported"):
        fsspec_storage("nosuchproto123://x", cache)


def test_location_helpers(tmp_path: Path) -> None:
    assert is_local_location("./ws") and is_local_location("file:///x")
    assert not is_local_location("s3://b/x")
    assert local_path_of("file:///a%20b/c") == Path("/a b/c")
    assert check_prefix("") == ""


def test_object_store_writes_go_straight_to_final_keys(cache: WorkingSetCache) -> None:
    """E-22: one whole-object put per write, to the final key; no temporary key, no rename."""
    puts: list[str] = []

    class Recording(NoRenameFileSystem):
        def pipe_file(self, path: str, value: bytes, *args: Any, **kwargs: Any) -> None:
            puts.append(path)
            super().pipe_file(path, value, *args, **kwargs)

    fs = Recording()
    root = f"norename://ws-{uuid.uuid4().hex}"
    storage = FsspecStorage(root, fs=fs, local_cache=cache)
    storage.write_bytes("a/b.json", b"1")
    storage.write_bytes("a/b.json", b"2")
    digest = storage.put_blob(b"x")
    storage.put_blob(b"x")  # put-if-absent: no second put
    prefix = root.removeprefix("norename:/")
    assert puts == [f"{prefix}/a/b.json", f"{prefix}/a/b.json", f"{prefix}/blobs/{digest}"]
    assert fs.attempts == [] and storage.read_bytes("a/b.json") == b"2"


def test_local_writes_still_use_atomic_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local roots keep temp file + fsync + rename (``docs/17`` §2.1)."""
    renamed: list[str] = []
    real = Path.replace

    def spy(self: Path, target: Any) -> Path:
        renamed.append(Path(target).name)
        return real(self, target)

    monkeypatch.setattr(Path, "replace", spy)
    LocalStorage(tmp_path / "ws").write_bytes("k.json", b"1")
    FsspecStorage((tmp_path / "ws2").as_uri()).write_bytes("k.json", b"1")
    assert renamed == ["k.json", "k.json"]
