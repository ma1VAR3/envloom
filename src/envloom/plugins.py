"""Resolution of pluggable backends (``docs/17`` §2, D-25..D-29).

A backend ``kind`` from configuration (``backends.*``) resolves to a factory in this order:

1. the built-in name table (:data:`BUILTIN_BACKENDS`; for storage also any installed fsspec
   protocol);
2. the entry-point group ``envloom.<group>`` (``envloom.storage``, ``envloom.catalog``,
   ``envloom.sandbox``, ``envloom.executor``, ``envloom.sinks``), matched by entry-point name;
3. an import path ``"package.module:attribute"``.

Factory calling convention (documented in ``docs/17`` §2):

- storage: ``factory(url=<workspace location>, local_cache=<WorkingSetCache>, **options)``;
  configured options never carry credentials; per-workspace secrets are merged in by the caller;
- catalog: ``factory(url=<catalog URL with {workspace} expanded>, **options)``; the kind is the
  URL scheme; options are the scope (``db_schema``, ``table_prefix``, only when set) plus
  per-workspace secrets;
- executor: ``factory(events=<EventBus>, **options)``;
- sandbox and sinks: ``factory(**options)``.

The built-in table and entry points are read-only; nothing here keeps mutable global state.
"""

import importlib
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Any, Final, Literal, cast, get_args

from envloom.catalog.base import Catalog
from envloom.config.models import BackendRef
from envloom.errors import ConfigError
from envloom.events.base import EventBus, EventSink
from envloom.jobs.base import JobExecutor
from envloom.sandbox.base import SandboxBackend
from envloom.storage.base import Storage
from envloom.storage.cache import WorkingSetCache
from envloom.storage.factory import check_no_secrets

__all__ = [
    "BUILTIN_BACKENDS",
    "BackendGroup",
    "build_catalog",
    "build_executor",
    "build_sandbox",
    "build_sink",
    "build_storage",
    "catalog_kind",
    "entry_point_group",
    "load_object",
    "resolve_factory",
]

BackendGroup = Literal["storage", "catalog", "sandbox", "executor", "sinks"]

#: Built-in backends: ``{group: {kind: "module:attr"}}``. Targets are imported lazily, so optional
#: implementations (e.g. Harbor, PostgreSQL drivers) only load when selected.
BUILTIN_BACKENDS: Final[Mapping[str, Mapping[str, str]]] = {
    "storage": {
        "local": "envloom.storage.factory:local_storage",
        "file": "envloom.storage.factory:local_storage",
        "s3": "envloom.storage.factory:s3_storage",
        "s3a": "envloom.storage.factory:s3_storage",
    },
    "catalog": {
        "sqlite": "envloom.catalog.sql:SqlCatalog",
        "postgresql": "envloom.catalog.sql:SqlCatalog",
        "postgres": "envloom.catalog.sql:SqlCatalog",
    },
    "sandbox": {
        "harbor": "envloom.sandbox.harbor:HarborSandbox",
        "unsafe_local": "envloom.sandbox.local:UnsafeLocalSandbox",
    },
    "executor": {"inprocess": "envloom.jobs.inprocess:InProcessExecutor"},
    "sinks": {
        "callback": "envloom.events.sinks:CallbackSink",
        "jsonl": "envloom.events.sinks:JsonlSink",
    },
}

_FSSPEC_FACTORY = "envloom.storage.factory:fsspec_storage"
_GENERIC_SQL_FACTORY = "envloom.catalog.sql:SqlCatalog"


def entry_point_group(group: BackendGroup) -> str:
    """Entry-point group name for a backend group, e.g. ``envloom.storage``."""
    return f"envloom.{group}"


def load_object(path: str) -> object:
    """Import ``"package.module:attribute"`` (dotted attributes allowed).

    Raises:
        ConfigError: If the path is malformed or cannot be imported.
    """
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ConfigError(f"expected an import path 'package.module:attribute', got {path!r}")
    try:
        obj: object = importlib.import_module(module_name)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot import {path!r}: {exc}") from exc
    return obj


def _fsspec_protocols() -> set[str]:
    import fsspec

    return set(fsspec.available_protocols())


def resolve_factory(group: BackendGroup, kind: str) -> Callable[..., object]:
    """Resolve ``kind`` in ``group`` to a factory (see the module docstring for the order).

    Raises:
        ConfigError: If nothing matches; the message lists the built-in kinds.
    """
    if group not in get_args(BackendGroup):
        raise ConfigError(f"unknown backend group {group!r}")
    target: object | None = None
    builtin = BUILTIN_BACKENDS[group].get(kind)
    if builtin is not None:
        target = load_object(builtin)
    elif group == "storage" and kind in _fsspec_protocols():
        target = load_object(_FSSPEC_FACTORY)
    else:
        matches = sorted(
            (ep for ep in entry_points(group=entry_point_group(group)) if ep.name == kind),
            key=lambda ep: ep.value,
        )
        if matches:
            target = matches[0].load()
        elif ":" in kind:
            target = load_object(kind)
        elif group == "catalog":
            # Any other SQLAlchemy dialect goes through the generic SQL catalog (D-26).
            target = load_object(_GENERIC_SQL_FACTORY)
    if target is None:
        known = ", ".join(sorted(BUILTIN_BACKENDS[group]))
        raise ConfigError(
            f"unknown {group} backend {kind!r}: not built in ({known}), not an entry point in "
            f"{entry_point_group(group)!r}, and not a 'module:attribute' import path"
        )
    if not callable(target):
        raise ConfigError(f"{group} backend {kind!r} resolved to a non-callable {target!r}")
    return cast(Callable[..., object], target)


def _check(obj: object, protocol: type, group: str, kind: str) -> None:
    if not isinstance(obj, protocol):
        raise ConfigError(
            f"{group} backend {kind!r} built {type(obj).__name__}, which does not implement "
            f"{protocol.__name__}"
        )


def _call(factory: Callable[..., object], group: str, kind: str, **kwargs: Any) -> object:
    try:
        return factory(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"cannot build {group} backend {kind!r}: {exc}") from exc


def catalog_kind(url: str) -> str:
    """The catalog kind of a URL: its scheme without the driver part.

    ``postgresql+psycopg://…`` has kind ``postgresql``.
    """
    scheme = url.split(":", 1)[0] if ":" in url else ""
    if not scheme:
        raise ConfigError(f"catalog URL {url!r} has no scheme (expected e.g. sqlite:///…)")
    return scheme.split("+", 1)[0].lower()


def build_storage(
    ref: BackendRef,
    url: str,
    local_cache: WorkingSetCache | None,
    *,
    secrets: Mapping[str, Any] | None = None,
) -> Storage:
    """Build the workspace storage from ``backends.storage``.

    Args:
        ref: The configured backend; its options must not contain credentials.
        url: Workspace location (local path or URL; for object stores, the key prefix).
        local_cache: Working-set cache handed to the factory.
        secrets: Per-workspace credential options merged over ``ref.options`` (never persisted).

    Raises:
        ConfigError: If the configured options contain credentials or the backend is unknown.
    """
    check_no_secrets(ref.options, "backends.storage.options")
    options: dict[str, Any] = {**ref.options, **(secrets or {})}
    factory = resolve_factory("storage", ref.kind)
    obj = _call(factory, "storage", ref.kind, url=url, local_cache=local_cache, **options)
    _check(obj, Storage, "storage", ref.kind)
    return cast(Storage, obj)


def build_catalog(url: str, *, options: Mapping[str, Any] | None = None) -> Catalog:
    """Build the catalog from an (already expanded) ``backends.catalog.url``.

    ``options`` (scope and per-workspace secrets) are passed to the factory as keyword arguments.
    """
    kind = catalog_kind(url)
    obj = _call(resolve_factory("catalog", kind), "catalog", kind, url=url, **(options or {}))
    _check(obj, Catalog, "catalog", kind)
    return cast(Catalog, obj)


def build_sandbox(ref: BackendRef) -> SandboxBackend:
    """Build the sandbox backend from ``backends.sandbox``."""
    obj = _call(resolve_factory("sandbox", ref.kind), "sandbox", ref.kind, **ref.options)
    _check(obj, SandboxBackend, "sandbox", ref.kind)
    return cast(SandboxBackend, obj)


def build_executor(ref: BackendRef, events: EventBus | None) -> JobExecutor:
    """Build the job executor from ``backends.executor``."""
    factory = resolve_factory("executor", ref.kind)
    obj = _call(factory, "executor", ref.kind, events=events, **ref.options)
    _check(obj, JobExecutor, "executor", ref.kind)
    return cast(JobExecutor, obj)


def build_sink(ref: BackendRef) -> EventSink:
    """Build one event sink from an entry of ``backends.sinks``."""
    obj = _call(resolve_factory("sinks", ref.kind), "sinks", ref.kind, **ref.options)
    _check(obj, EventSink, "sinks", ref.kind)
    return cast(EventSink, obj)
