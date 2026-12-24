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
from typing import TYPE_CHECKING, Any, Self

import yaml
from pydantic import JsonValue, ValidationError

from envloom import __version__
from envloom.calibration import (
    CalibrationDesign,
    CalibrationResult,
    latest_calibration,
    list_calibrations,
)
from envloom.catalog.base import Catalog
from envloom.catalog.sql import expand_catalog_url
from envloom.config.loading import deep_merge, load_config
from envloom.config.models import BackendRef, DifficultyConfig, EnvloomConfig, Goal
from envloom.difficulty.info import CompositionName
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.prior import GlobalPrior, load_global_prior, save_global_prior
from envloom.errors import ConfigError, FamilyNotFoundError, WorkspaceError
from envloom.events.base import EventSink
from envloom.events.bus import AsyncEventBus
from envloom.events.sinks import CallbackSink, EventCallback
from envloom.families.registry import get_family
from envloom.jobs.base import JobExecutor, JobFn, JobHandle
from envloom.llm.base import LLMClient
from envloom.llm.client import CachedLLMClient
from envloom.onboarding.pipeline import Visibility
from envloom.plugins import build_catalog, build_executor, build_sandbox, build_sink, build_storage
from envloom.reports.cost import CostEstimate, PlanKind
from envloom.runner.base import BuiltinAgent, Runner
from envloom.runner.budget import RolloutBudget
from envloom.sandbox.base import SandboxBackend
from envloom.schemas._base import RewardMode
from envloom.schemas.export import ExportSpec
from envloom.schemas.profile import TargetProfile
from envloom.schemas.repo import RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed
from envloom.storage.base import Storage
from envloom.storage.cache import WorkingSetCache
from envloom.storage.factory import is_local_location
from envloom.workspace import offline, ops
from envloom.workspace.context import WorkspaceContext
from envloom.workspace.credentials import WorkspaceCredentials
from envloom.workspace.difficulty import WorkspaceUnitInfo, model_updated_publisher

if TYPE_CHECKING:
    from envloom.schemas.session import SessionStatus
    from envloom.session.core import OnlineSession, ReplayReport
    from envloom.teacher.base import TeacherFactory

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


def _catalog_options(
    cfg: EnvloomConfig, credentials: WorkspaceCredentials | None
) -> dict[str, Any]:
    """Catalog factory options: the configured scope (only when set) plus per-workspace secrets."""
    ref = cfg.backends.catalog
    options: dict[str, Any] = {}
    if ref.db_schema is not None:
        options["db_schema"] = ref.db_schema
    if ref.table_prefix:
        options["table_prefix"] = ref.table_prefix
    if credentials is not None:
        options.update(credentials.catalog_options)
    return options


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
        credentials: WorkspaceCredentials | None = None,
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
        self.credentials = credentials
        """Per-workspace secrets (never stored); the runner reads ``inference_api_keys``."""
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
        credentials: WorkspaceCredentials | None = None,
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
            credentials: Secrets for the storage and catalog built from ``backends.*``, for this
                workspace only; never written to ``envloom.yaml`` (``docs/17`` §6 E-03).

        Raises:
            WorkspaceError: If a workspace already exists at ``location``.
        """
        loc = str(location)
        cfg = _coerce_config(config)
        local_cache = WorkingSetCache.from_config(cfg.resources)
        if storage is None:
            storage = build_storage(
                _storage_ref(loc, cfg.backends.storage),
                loc,
                local_cache,
                secrets=credentials.storage_options if credentials else None,
            )
        if storage.exists(CONFIG_KEY):
            raise WorkspaceError(f"a workspace already exists at {loc}; use Workspace.open")
        body = cfg.model_dump(mode="json", exclude={"workspace"})
        storage.write_bytes(CONFIG_KEY, yaml.safe_dump(body, sort_keys=True).encode("utf-8"))
        _log.info("initialized workspace at %s", storage.url)
        return cls._assemble(
            loc, cfg, storage, local_cache, catalog, sandbox, executor, sinks, llm, credentials
        )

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
        credentials: WorkspaceCredentials | None = None,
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
                secrets=credentials.storage_options if credentials else None,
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
        return cls._assemble(
            loc, cfg, storage, local_cache, catalog, sandbox, executor, sinks, llm, credentials
        )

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
        credentials: WorkspaceCredentials | None = None,
    ) -> Self:
        if catalog is None:
            catalog = build_catalog(
                expand_catalog_url(cfg.backends.catalog.url, location),
                options=_catalog_options(cfg, credentials),
            )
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
            credentials=credentials,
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

    # --- offline operations (docs/08 §1; implemented in envloom.workspace.ops) ---
    def onboard(
        self,
        refs: Sequence[str],
        *,
        visibility: Visibility | None = None,
        parallel: int = 4,
    ) -> JobHandle:
        """Onboard repositories as a job; its result is ``{repo_ids, failed}`` (``docs/03``).

        ``visibility`` is required for git, local and archive references (D-31).
        """
        refs = list(refs)
        return self.run_job(
            "onboard",
            lambda rep: ops.onboard_refs(
                self, refs, visibility=visibility, parallel=parallel, reporter=rep
            ),
        )

    def build_assets(
        self,
        families: Sequence[str] = ("bugfix", "testwrite", "reconstruct"),
        *,
        repo_ids: Sequence[str] | None = None,
    ) -> JobHandle:
        """Build asset pools for accepted repositories as a job (``docs/04``).

        The job result is ``{pools, skipped}``: one ``AssetPoolSummary`` per built pool and the
        reason for every ineligible (repo, family) pair.
        """
        fams = list(families)
        ids = None if repo_ids is None else list(repo_ids)
        return self.run_job(
            "build_assets",
            lambda rep: ops.build_family_assets(self, fams, repo_ids=ids, reporter=rep),
        )

    def eligibility(self, repo_id: str) -> dict[str, tuple[bool, str]]:
        """Which enabled families can use a repository, and why not (``docs/04`` §2)."""
        return ops.eligibility(self, repo_id)

    def sample_specs(
        self,
        family: str,
        repo_id: str,
        *,
        n: int,
        units_per_task: int = 1,
        seed: int | None = None,
    ) -> list[VariantSpec]:
        """Random valid variant specs with default knobs for inspection (sessions use a teacher)."""
        return ops.sample_specs(
            self, family, repo_id, n=n, units_per_task=units_per_task, seed=seed
        )

    def materialize(
        self, spec: VariantSpec, *, run_gates: bool = True, check_determinism: bool = True
    ) -> Task:
        """Materialize a variant spec into ``tasks/<task_id>/`` and record it in the catalog."""
        return ops.materialize_spec(
            self, spec, run_gates=run_gates, check_determinism=check_determinism
        )

    # --- difficulty model (docs/06; envloom.workspace.difficulty) ---
    def difficulty_model(
        self,
        *,
        seed: int | None = None,
        config: DifficultyConfig | None = None,
        reward_modes: Mapping[str, RewardMode] | None = None,
        compositions: Mapping[str, CompositionName] | None = None,
        use_global_prior: bool = True,
        publish_events: bool = True,
        auto_refit: bool = True,
    ) -> IrtModel:
        """A new IRT difficulty model wired to this workspace (``docs/06`` §8).

        Unit features come from the catalog through ``Family.unit_features``; composition rules,
        knob directions and knob level orders from the registered family plugins (see
        :mod:`envloom.workspace.difficulty` for the rule mapping). The workspace-global prior
        ``difficulty/global_prior.json`` is loaded from this workspace's storage if present.

        Args:
            seed: Seed of the model's derived random numbers (default: derived from the
                workspace seed).
            config: ``difficulty:`` settings (default: the workspace's).
            reward_modes: Reward mode per family (default: each plugin's default mode).
            compositions: Explicit composition rule per family.
            use_global_prior: Start from the workspace-global prior when one exists.
            publish_events: Publish a ``model_updated`` event for every online update and refit.
            auto_refit: Refit periodically and on ``advance`` (``docs/06`` §3).
        """
        return IrtModel(
            config or self.config.difficulty,
            WorkspaceUnitInfo(self, reward_modes=reward_modes, compositions=compositions),
            global_prior=self.load_difficulty_prior() if use_global_prior else None,
            seed=derive_seed(self.config.seed, "difficulty") if seed is None else seed,
            auto_refit=auto_refit,
            on_report=model_updated_publisher(self) if publish_events else None,
        )

    def load_difficulty_prior(self) -> GlobalPrior | None:
        """The workspace-global difficulty prior, or ``None`` if none was saved yet."""
        return load_global_prior(self.storage)

    def save_difficulty_prior(self, model: IrtModel) -> GlobalPrior:
        """Export ``model``'s population parameters as the workspace-global prior and save it.

        Overwrites ``difficulty/global_prior.json`` in this workspace only (E-04): a model built by
        :meth:`difficulty_model` started from the previous prior, so its fit already includes it.
        """
        prior = model.export_global_prior()
        save_global_prior(self.storage, prior)
        return prior

    def session(
        self,
        name: str,
        *,
        config: Path | Mapping[str, Any] | None = None,
        seed: int | None = None,
        policy_version: str | None = None,
        teacher: "TeacherFactory | None" = None,
        holder: str | None = None,
        ability_prior: tuple[float, float] | None = None,
        background: bool = True,
    ) -> "OnlineSession":
        """Create or resume an online session; same name ⇒ resume (``docs/08`` §1).

        See :func:`envloom.session.core.open_session` for the arguments. ``policy_version`` is
        required to create a session; ``teacher`` is a factory
        ``(context, settings, seed) -> Teacher`` (default: :func:`envloom.teacher.make_teacher`).
        """
        from envloom.session.core import open_session  # session code imports the workspace

        return open_session(
            self,
            name,
            config=config,
            seed=seed,
            policy_version=policy_version,
            teacher=teacher,
            holder=holder,
            ability_prior=ability_prior,
            background=background,
        )

    def session_status(
        self, name: str, *, teacher: "TeacherFactory | None" = None
    ) -> "SessionStatus":
        """A session's status from storage, read-only (no lease); see ``peek_session_status``."""
        from envloom.session.core import peek_session_status

        return peek_session_status(self, name, teacher=teacher)

    def replay_session(
        self,
        name: str,
        *,
        teacher: "TeacherFactory | None" = None,
        until_seq: int | None = None,
    ) -> "ReplayReport":
        """Rebuild a session from its event log and check every decision (``docs/09`` §6)."""
        from envloom.session.core import replay_session

        return replay_session(self, name, teacher=teacher, until_seq=until_seq)

    # --- offline rollouts, calibration and estimates (envloom.workspace.offline) ---
    def rollout_runner(self, *, budget_usd: float | None = None) -> Runner:
        """The rollout runner: ``self.runner`` if one was set, else the configured one.

        The built-in runner (``runner.harness: builtin``) runs on this workspace's sandbox
        backend and stores trajectories here (``docs/08`` §5, E-13).
        """
        if self.runner is not None:
            return self.runner
        return offline.build_runner(self, budget=RolloutBudget(budget_usd))

    def run_task(
        self,
        task_id: str,
        agent: TargetProfile | BuiltinAgent,
        *,
        n: int = 1,
        policy_version: str | None = None,
        budget_usd: float | None = None,
        force: bool = False,
    ) -> list[RolloutResult]:
        """Run ``n`` rollouts of a profile (or ``oracle``/``nop``) on one task, blocking.

        Trajectories go to ``trajectories/adhoc/<rollout_id>.json``. See
        :func:`envloom.workspace.offline.run_task`.
        """
        return offline.run_task(
            self,
            task_id,
            agent,
            n=n,
            policy_version=policy_version,
            budget_usd=budget_usd,
            force=force,
        )

    def calibrate(
        self,
        profile: TargetProfile,
        *,
        preset: str | None = None,
        n_tasks: int | None = None,
        rollouts_per_task: int | None = None,
        budget_usd: float | None = None,
        sizes: Sequence[int] | None = None,
        families: Sequence[str] | None = None,
        repo_ids: Sequence[str] | None = None,
        design: CalibrationDesign | None = None,
        run_id: str | None = None,
        force: bool = False,
    ) -> JobHandle:
        """Calibrate ``profile`` offline as a job; its result is a ``CalibrationResult`` (JSON).

        Runs ``rollouts_per_task`` rollouts on ``n_tasks`` designed variants (default design:
        anchors spread over repos, families and ``sizes``; pass ``design`` to plug in a
        teacher), records them in the catalog, fits the profile's ability on a separate
        offline chain and stores it under ``calibrations/<run_id>/``
        (:meth:`calibrated_ability`). Defaults come from the ``calibration`` config section.
        Pass an existing ``run_id`` to resume a run.

        Raises:
            ConfigError: Without a budget (argument or ``calibration.budget_usd``).
            BudgetExceededError: If the upper estimate exceeds the budget (or prices are
                unknown) and ``force`` is false. During the run, a wave of tasks starts only
                while the spend plus its upper estimate fits the budget.
        """
        return offline.start_calibration(
            self,
            profile,
            preset=preset,
            n_tasks=n_tasks,
            rollouts_per_task=rollouts_per_task,
            budget_usd=budget_usd,
            sizes=sizes,
            families=families,
            repo_ids=repo_ids,
            design=design,
            runner=self.runner,
            run_id=run_id,
            force=force,
        )

    def generate(
        self,
        profile: TargetProfile,
        n: int,
        *,
        band: tuple[float, float] | None = None,
        goal: Goal | None = None,
        families: Sequence[str] | None = None,
        budget_usd: float | None = None,
        rollouts_per_task: int | None = None,
        batch_size: int | None = None,
        max_rounds: int | None = None,
        margin: float = 0.1,
        teacher: "TeacherFactory | None" = None,
        run_id: str | None = None,
        force: bool = False,
    ) -> JobHandle:
        """Generate ``n`` calibrated tasks in the band for a fixed profile, as a job (D-34).

        Runs the teacher against the profile in a dedicated session (``generate-<run_id>``):
        propose, roll out with :meth:`rollout_runner` (``rollouts_per_task`` per task, default
        ``calibration.rollouts_per_task``), update the model, until ``n`` built tasks have a 90%
        interval inside ``band`` widened by ``margin`` [DEFAULT 0.1], or the budget is spent. The
        model starts from :meth:`calibrated_ability` when the profile was calibrated. The job's
        result is a :class:`~envloom.session.generate.GenerateResult` (JSON) listing the tasks
        with their estimates. Pass the ``run_id`` of an earlier run to resume it. See
        :mod:`envloom.session.generate`.

        Raises:
            ConfigError: Without ``budget_usd``.
            BudgetExceededError: If the upper estimate exceeds the budget (or prices are
                unknown) and ``force`` is false.
        """
        from envloom.session.generate import start_generate

        return start_generate(
            self,
            profile,
            n,
            band=band,
            goal=goal,
            families=families,
            budget_usd=budget_usd,
            rollouts_per_task=rollouts_per_task,
            batch_size=batch_size,
            max_rounds=max_rounds,
            margin=margin,
            runner=self.runner,
            teacher=teacher,
            run_id=run_id,
            force=force,
        )

    def calibrations(self, profile_id: str | None = None) -> list[CalibrationResult]:
        """Finished calibration runs (optionally of one profile), oldest first."""
        return list_calibrations(self.storage, profile_id)

    def calibrated_ability(self, profile_id: str) -> CalibrationResult | None:
        """The newest calibration of ``profile_id`` with an ability estimate (``docs/07`` §9).

        Start a session chain from it with
        ``model.advance(version, 0, new_chain=True, prior_mean=m, prior_sd=s)`` where
        ``(m, s) = result.prior()``.
        """
        return latest_calibration(self.storage, profile_id)

    def estimate_cost(
        self,
        plan: PlanKind = "calibrate",
        *,
        profile: TargetProfile | None = None,
        n_tasks: int | None = None,
        rollouts_per_task: int | None = None,
        n_units: int = 0,
        families: Sequence[str] | None = None,
        budget_usd: float | None = None,
    ) -> CostEstimate:
        """Cost and time estimate of a planned operation (``docs/11`` §4, E-14).

        ``plan`` is ``calibrate``, ``generate``, ``session`` or ``assets``; see
        :func:`envloom.reports.estimate_plan`. Uses this workspace's config for defaults and
        parallelism, and its measured rollouts and build times when there are enough.
        """
        return offline.estimate_workspace_cost(
            self,
            plan,
            profile=profile,
            n_tasks=n_tasks,
            rollouts_per_task=rollouts_per_task,
            n_units=n_units,
            families=families,
            budget_usd=budget_usd,
        )

    def export(self, spec: ExportSpec) -> Path:
        """Export an immutable packet (``docs/08`` §6)."""
        raise NotImplementedError("export lands in Phase 4")

    def import_tasks(self, source: str) -> list[str]:
        """Import external Harbor tasks as the ``imported`` family."""
        raise NotImplementedError("import lands in Phase 4")
