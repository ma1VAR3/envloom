"""Backend resolution (``envloom.plugins``, ``docs/17`` §2)."""

from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from envloom import plugins
from envloom.catalog import SqlCatalog
from envloom.config.models import BackendRef
from envloom.errors import ConfigError
from envloom.events import AsyncEventBus, CallbackSink, JsonlSink
from envloom.jobs import InProcessExecutor
from envloom.sandbox.local import UnsafeLocalSandbox
from envloom.storage import FsspecStorage, LocalStorage, WorkingSetCache
from envloom.storage.factory import fsspec_storage, local_storage


def make_sink(**options: object) -> CallbackSink:
    """Factory used through an entry point and an import path."""
    return CallbackSink(name=str(options.get("name", "custom")))


def not_a_sink() -> object:
    return object()


NOT_CALLABLE = 3


def test_builtins_resolve() -> None:
    assert plugins.resolve_factory("storage", "local") is local_storage
    assert plugins.resolve_factory("storage", "memory") is fsspec_storage  # any fsspec protocol
    assert plugins.resolve_factory("catalog", "sqlite") is SqlCatalog
    assert plugins.resolve_factory("catalog", "mysql") is SqlCatalog  # generic SQL fallback
    assert plugins.resolve_factory("sandbox", "unsafe_local") is UnsafeLocalSandbox
    assert plugins.resolve_factory("executor", "inprocess") is InProcessExecutor
    assert plugins.resolve_factory("sinks", "jsonl") is JsonlSink
    assert plugins.entry_point_group("sinks") == "envloom.sinks"


def test_entry_points_and_import_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = EntryPoint(name="custom", value="tests.test_plugins:make_sink", group="envloom.sinks")
    monkeypatch.setattr(plugins, "entry_points", lambda group: [ep] if group == ep.group else [])
    assert plugins.resolve_factory("sinks", "custom") is make_sink
    assert plugins.resolve_factory("sinks", "tests.test_plugins:make_sink") is make_sink
    sink = plugins.build_sink(BackendRef(kind="custom", options={"name": "x"}))
    assert sink.name == "x"


def test_resolution_errors() -> None:
    with pytest.raises(ConfigError, match="unknown sinks backend"):
        plugins.resolve_factory("sinks", "nope")
    with pytest.raises(ConfigError, match="non-callable"):
        plugins.resolve_factory("sinks", "tests.test_plugins:NOT_CALLABLE")
    with pytest.raises(ConfigError, match="does not implement"):
        plugins.build_sink(BackendRef(kind="tests.test_plugins:not_a_sink"))
    with pytest.raises(ConfigError, match="cannot build"):
        plugins.build_sandbox(BackendRef(kind="unsafe_local", options={"bogus": 1}))
    with pytest.raises(ConfigError, match="unknown backend group"):
        plugins.resolve_factory("bogus", "x")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="import path"):
        plugins.load_object("no_colon")
    with pytest.raises(ConfigError, match="no scheme"):
        plugins.catalog_kind("catalog.sqlite")


def test_builders(tmp_path: Path) -> None:
    cache = WorkingSetCache(tmp_path / "c", 10**6)
    local = plugins.build_storage(BackendRef(kind="local"), str(tmp_path / "ws"), cache)
    assert isinstance(local, LocalStorage)
    mem = plugins.build_storage(BackendRef(kind="memory"), "memory://plug-x", cache)
    assert isinstance(mem, FsspecStorage)
    cat = plugins.build_catalog("sqlite://")
    assert isinstance(cat, SqlCatalog)
    scoped = plugins.build_catalog("sqlite://", options={"table_prefix": "ws_a_"})
    assert isinstance(scoped, SqlCatalog) and scoped.tables.repos.name == "ws_a_repos"
    assert plugins.catalog_kind("postgresql+psycopg://h/db") == "postgresql"
    with AsyncEventBus() as bus:
        ex = plugins.build_executor(BackendRef(kind="inprocess", options={"max_workers": 2}), bus)
        assert isinstance(ex, InProcessExecutor)
        ex.shutdown()
    assert isinstance(plugins.build_sandbox(BackendRef(kind="unsafe_local")), UnsafeLocalSandbox)
    sink = plugins.build_sink(BackendRef(kind="jsonl", options={"path": str(tmp_path / "e.jsonl")}))
    sink.close()


def test_storage_secrets_only_per_workspace(tmp_path: Path) -> None:
    """Credentials are refused in configuration but reach the factory through ``secrets``."""
    cache = WorkingSetCache(tmp_path / "c", 10**6)
    with pytest.raises(ConfigError, match="credentials"):
        plugins.build_storage(
            BackendRef(kind="memory", options={"secret": "x"}), "memory://plug-s", cache
        )
    built = plugins.build_storage(
        BackendRef(kind="memory", options={"endpoint_url": "http://cfg"}),
        "memory://plug-s",
        cache,
        secrets={"key": "k-a", "secret": "s-a"},
    )
    assert isinstance(built, FsspecStorage)
    opts = built._fs.storage_options
    assert (opts["key"], opts["secret"], opts["endpoint_url"]) == ("k-a", "s-a", "http://cfg")
