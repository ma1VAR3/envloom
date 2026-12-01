"""The :class:`Workspace` facade (``docs/08`` §1, ``docs/02`` §3, ``docs/17``).

A workspace is a set of keys in a :class:`~envloom.storage.Storage` (``envloom.yaml``, ``repos/``,
``assets/``, ``tasks/``, ``sessions/``, ``exports/``, ``cache/``) plus a
:class:`~envloom.catalog.Catalog` index. Every infrastructure dependency is built from
``backends.*`` through :mod:`envloom.plugins` or passed in as an object, and nothing is kept in
module-level state, so many workspaces can be open in one process.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import JsonValue, ValidationError

from envloom import __version__
from envloom.catalog.base import Catalog
from envloom.catalog.sql import expand_catalog_url
from envloom.config.loading import deep_merge, load_config
from envloom.config.models import BackendRef, EnvloomConfig
from envloom.errors import ConfigError, FamilyNotFoundError, WorkspaceError
from envloom.events.base import EventSink
from envloom.events.bus import AsyncEventBus
from envloom.events.sinks import CallbackSink, EventCallback
from envloom.families.registry import get_family
from envloom.jobs.base import JobExecutor, JobFn, JobHandle
from envloom.llm.base import LLMClient
from envloom.llm.client import CachedLLMClient
from envloom.plugins import build_catalog, build_executor, build_sandbox, build_sink, build_storage
from envloom.runner.base import Runner
from envloom.sandbox.base import SandboxBackend
from envloom.schemas.export import ExportSpec
from envloom.schemas.profile import TargetProfile
from envloom.schemas.repo import RepoStatus
from envloom.session.base import Session
from envloom.storage.base import Storage
from envloom.storage.cache import WorkingSetCache
from envloom.storage.factory import is_local_location
from envloom.workspace.context import WorkspaceContext

__all__ = ["CONFIG_KEY", "ConfigInput", "Workspace"]

_log = logging.getLogger(__name__)

#: Storage key of the workspace configuration file.
CONFIG_KEY = "envloom.yaml"

ConfigInput = EnvloomConfig | Mapping[str, Any] | Path | None
"""A configuration object, a mapping of settings, a YAML file, or ``None`` for defaults."""


def _coerce_config(config: ConfigInput) -> EnvloomConfig:
    if config is None:
        return EnvloomConfig()
    if isinstance(config, EnvloomConfig):
        return config
    if isinstance(config, Path):
        return load_config([config])
    return load_config(overrides=config)


def _storage_ref(location: str, ref: BackendRef) -> BackendRef:
    """Infer the storage kind from the location when config left it at the default ``local``."""
    if ref.kind == "local" and not is_local_location(location):
        return BackendRef(kind=location.split("://", 1)[0], options=ref.options)
    return ref


class Workspace:
    """Repos, assets, tasks, sessions, exports and caches behind pluggable backends.

    Use :meth:`init` or :meth:`open`; the constructor only assembles already-built parts.
    """

    def __init__(
        self,
        *,
        location: str,
        config: EnvloomConfig,
        storage: Storage,
        catalog: Catalog,
        events: AsyncEventBus,
        local_cache: WorkingSetCache,
        sandbox: SandboxBackend | None = None,
        executor: JobExecutor | None = None,
        llm: LLMClient | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.location = location
        self.config = config.model_copy(
            update={"workspace": config.workspace.model_copy(update={"path": location})}
        )
        self.storage = storage
        self.catalog = catalog
        self.events = events
        self.local_cache = local_cache
        self.runner = runner
        self._sandbox = sandbox
        self._executor = executor
        self._llm = llm
        self._closed = False

    # --- construction ---
    @classmethod
    def init(
        cls,
        location: str | Path,
        *,
        config: ConfigInput = None,
        storage: Storage | None = None,
        catalog: Catalog | None = None,
        sandbox: SandboxBackend | None = None,
        executor: JobExecutor | None = None,
        sinks: Sequence[EventSink] = (),
        llm: LLMClient | None = None,
    ) -> Self:
        """Create a new workspace and migrate its catalog.

        Args:
            location: Local directory or storage URL (``s3://bucket/prefix``).
            config: Configuration object, mapping or YAML file; written to ``envloom.yaml``.
            storage: Ready-made storage (overrides ``backends.storage``).
            catalog: Ready-made catalog (overrides ``backends.catalog``).
            sandbox: Ready-made sandbox backend (overrides ``backends.sandbox``).
            executor: Ready-made job executor (overrides ``backends.executor``).
            sinks: Extra event sinks besides those in ``backends.sinks``.
            llm: Ready-made LLM client (overrides the ``llm`` section).

        Raises:
            WorkspaceError: If a workspace already exists at ``location``.
        """
        loc = str(location)
        cfg = _coerce_config(config)
        local_cache = WorkingSetCache.from_config(cfg.resources)
        if storage is None:
            storage = build_storage(_storage_ref(loc, cfg.backends.storage), loc, local_cache)
        if storage.exists(CONFIG_KEY):
            raise WorkspaceError(f"a workspace already exists at {loc}; use Workspace.open")
        body = cfg.model_dump(mode="json", exclude={"workspace"})
        storage.write_bytes(CONFIG_KEY, yaml.safe_dump(body, sort_keys=True).encode("utf-8"))
        _log.info("initialized workspace at %s", storage.url)
        return cls._assemble(loc, cfg, storage, local_cache, catalog, sandbox, executor, sinks, llm)

    @classmethod
    def open(
        cls,
        location: str | Path,
        *,
        overrides: Mapping[str, Any] | None = None,
        storage: Storage | None = None,
        catalog: Catalog | None = None,
        sandbox: SandboxBackend | None = None,
        executor: JobExecutor | None = None,
        sinks: Sequence[EventSink] = (),
        llm: LLMClient | None = None,
    ) -> Self:
        """Open an existing workspace; its ``envloom.yaml`` is merged with ``overrides``.

        ``overrides["backends"]["storage"]`` (or the ``storage`` object) is used to reach the
        workspace in the first place, e.g. to pass an S3 ``endpoint_url``. Other arguments are as
        in :meth:`init`.

        Raises:
            WorkspaceError: If there is no workspace at ``location``.
            ConfigError: If the stored configuration plus overrides is invalid.
        """
        loc = str(location)
        boot = load_config(overrides=overrides or {})
        if storage is None:
            storage = build_storage(
                _storage_ref(loc, boot.backends.storage),
                loc,
                WorkingSetCache.from_config(boot.resources),
            )
        if not storage.exists(CONFIG_KEY):
            raise WorkspaceError(f"no workspace at {loc} (missing {CONFIG_KEY}); run envloom init")
        try:
            stored = yaml.safe_load(storage.read_bytes(CONFIG_KEY)) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"cannot parse {CONFIG_KEY} in {loc}: {exc}") from exc
        if not isinstance(stored, dict):
            raise ConfigError(f"{CONFIG_KEY} in {loc} must contain a mapping")
        try:
            cfg = EnvloomConfig.model_validate(deep_merge(stored, overrides or {}))
        except ValidationError as exc:
            raise ConfigError(f"invalid configuration in {loc}:\n{exc}") from exc
        local_cache = WorkingSetCache.from_config(cfg.resources)
        return cls._assemble(loc, cfg, storage, local_cache, catalog, sandbox, executor, sinks, llm)

    @classmethod
    def _assemble(
        cls,
        location: str,
        cfg: EnvloomConfig,
        storage: Storage,
        local_cache: WorkingSetCache,
        catalog: Catalog | None,
        sandbox: SandboxBackend | None,
        executor: JobExecutor | None,
        sinks: Sequence[EventSink],
        llm: LLMClient | None,
    ) -> Self:
        if catalog is None:
            catalog = build_catalog(expand_catalog_url(cfg.backends.catalog.url, location))
        catalog.migrate()
        configured = [build_sink(ref) for ref in cfg.backends.sinks]
        bus = AsyncEventBus([*configured, *sinks])
        return cls(
            location=location,
            config=cfg,
            storage=storage,
            catalog=catalog,
            events=bus,
            local_cache=local_cache,
            sandbox=sandbox,
            executor=executor,
            llm=llm,
        )

    # --- lazily built backends ---
    @property
    def sandbox(self) -> SandboxBackend:
        """Sandbox backend (``backends.sandbox``), built on first use."""
        if self._sandbox is None:
            self._sandbox = build_sandbox(self.config.backends.sandbox)
        return self._sandbox

    @property
    def executor(self) -> JobExecutor:
        """Job executor (``backends.executor``), built on first use."""
        if self._executor is None:
            self._executor = build_executor(self.config.backends.executor, self.events)
        return self._executor

    @property
    def llm(self) -> LLMClient:
        """The workspace's LLM client (``llm`` section), built on first use."""
        if self._llm is None:
            self._llm = CachedLLMClient.from_config(
                self.config,
                self.storage,
                family_configs=self.family_configs(),
                events=self.events,
                tool_version=__version__,
            )
        return self._llm

    def llm_for(self, family: str | None) -> LLMClient | None:
        """The LLM client, or ``None`` when every LLM role is disabled for ``family``."""
        client = self.llm
        if isinstance(client, CachedLLMClient) and not client.policy.any_enabled(family):
            return None
        return client

    def family_config(self, family: str) -> Mapping[str, JsonValue]:
        """Effective ``families.<family>`` settings (defaults of a registered family applied)."""
        raw = self.config.families.get(family, {})
        try:
            model = get_family(family).config_model()
        except FamilyNotFoundError:
            return raw
        try:
            return dict(model.model_validate(raw).model_dump(mode="json"))
        except ValidationError as exc:
            raise ConfigError(f"invalid configuration of family {family!r}:\n{exc}") from exc

    def family_configs(self) -> dict[str, Mapping[str, JsonValue]]:
        """:meth:`family_config` of every configured family."""
        return {name: self.family_config(name) for name in sorted(self.config.families)}

    # --- events and jobs ---
    def subscribe(self, fn: EventCallback) -> Callable[[], None]:
        """Call ``fn`` for every event published in this workspace; returns an unsubscribe."""
        sink = next((s for s in self.events.sinks if isinstance(s, CallbackSink)), None)
        if sink is None:
            sink = CallbackSink()
            self.events.add_sink(sink)
        return sink.subscribe(fn)

    def run_job(self, name: str, fn: JobFn) -> JobHandle:
        """Submit ``fn`` to the executor; returns immediately with a handle (D-28)."""
        return self.executor.submit(name, fn)

    def context(self, family: str) -> WorkspaceContext:
        """Services for one family call (build, materialize or gate); use as a context manager."""
        return WorkspaceContext(self, family)

    # --- repository decisions ---
    def accept(self, repo_ids: Sequence[str]) -> None:
        """Accept onboarded repositories for task generation."""
        self._set_status(repo_ids, "accepted")

    def reject(self, repo_ids: Sequence[str]) -> None:
        """Reject onboarded repositories."""
        self._set_status(repo_ids, "rejected")

    def set_holdout(self, repo_ids: Sequence[str], holdout: bool = True) -> None:
        """Mark repositories as held out for overfitting detection (D-09)."""
        repos = [self.catalog.get_repo(r) for r in repo_ids]  # all must exist before any change
        for repo in repos:
            self.catalog.set_repo_status(repo.repo_id, repo.status, holdout=holdout)

    def _set_status(self, repo_ids: Sequence[str], status: RepoStatus) -> None:
        for rid in repo_ids:
            self.catalog.get_repo(rid)
        for rid in repo_ids:
            self.catalog.set_repo_status(rid, status)

    # --- lifecycle ---
    def close(self) -> None:
        """Wait for running jobs, deliver pending events and release connections (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        self.events.close()
        close = getattr(self.catalog, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Workspace({self.storage.url!r})"

    # --- operations wired by other streams ---
    def onboard(self, refs: Sequence[str], *, parallel: int = 4) -> list[str]:
        """Onboard repositories; returns repo IDs (``docs/03``)."""
        raise NotImplementedError("Workspace.onboard is wired at Phase 1 integration (onboarding)")

    def build_assets(self, families: Sequence[str] = ("bugfix",)) -> None:
        """Build asset pools for accepted repositories (``docs/04``)."""
        raise NotImplementedError("Workspace.build_assets is wired at Phase 1 integration")

    def session(
        self,
        name: str,
        *,
        config: Path | None = None,
        seed: int | None = None,
        policy_version: str,
    ) -> Session:
        """Create or resume an online session (``docs/08`` §1)."""
        raise NotImplementedError("sessions land in Phase 3")

    def calibrate(
        self, profile: TargetProfile, *, preset: str | None = None, budget_usd: float
    ) -> None:
        """Run offline calibration rollouts against ``profile``."""
        raise NotImplementedError("calibration lands in Phase 3")

    def export(self, spec: ExportSpec) -> Path:
        """Export an immutable packet (``docs/08`` §6)."""
        raise NotImplementedError("export lands in Phase 4")

    def import_tasks(self, source: str) -> list[str]:
        """Import external Harbor tasks as the ``imported`` family."""
        raise NotImplementedError("import lands in Phase 4")
