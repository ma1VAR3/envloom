"""Configuration models (``docs/12-config-reference.md``).

Defaults here are the normative defaults of the spec. Family-specific settings live under
``families.<name>`` as raw mappings and are validated by the family's own config model
(``Family.config_model()``), so the core never imports a family (dependency rule, ``docs/01`` §3).
"""

from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, JsonValue, field_validator, model_validator

from envloom.schemas._base import Probability, Record

__all__ = [
    "GOAL_HELP",
    "BackendRef",
    "BackendsConfig",
    "CalibrationConfig",
    "CatalogBackendConfig",
    "DifficultyConfig",
    "EnvloomConfig",
    "ExportConfig",
    "Goal",
    "HarborConfig",
    "LLMCacheConfig",
    "LLMConfig",
    "LLMDefaults",
    "LLMProviderConfig",
    "LoggingConfig",
    "ModelPricing",
    "OnboardingConfig",
    "OnboardingThresholds",
    "ResourcesConfig",
    "ReviewConfig",
    "RunnerConfig",
    "SessionBudgets",
    "SessionConfig",
    "TeacherConfig",
]


Goal = Literal["bug_fixing", "test_writing", "codebase_specialization", "general"]
"""User goal that drives the default family mix (``docs/17`` §4, D-32)."""

#: Help text of every goal, for machine-readable descriptions (``envloom.introspect``, E-15).
GOAL_HELP: dict[Goal, str] = {
    "bug_fixing": "Better at finding and fixing bugs (mostly bug-fix tasks).",
    "test_writing": "Better at writing strong tests (mostly test-writing tasks).",
    "codebase_specialization": (
        "A model that knows these codebases (mostly function reconstruction, plus tests and fixes)."
    ),
    "general": "Broad software-engineering skill (equal weights over enabled families).",
}


class ResourcesConfig(Record):
    """Local resource limits and the local working set (``docs/17`` §2.1)."""

    max_parallel_containers: int = Field(default=8, ge=1)
    max_parallel_cpu_jobs: int = Field(default=8, ge=1)
    local_cache_dir: str = "~/.cache/envloom"
    local_cache_max_gb: float = Field(default=50.0, gt=0)


class BackendRef(Record):
    """A pluggable backend: an entry-point name or import path plus its options (``docs/17`` §2)."""

    kind: str = Field(min_length=1)
    options: dict[str, JsonValue] = Field(default_factory=dict)


class CatalogBackendConfig(Record):
    """Catalog location as a SQLAlchemy URL; ``{workspace}`` expands to the workspace (D-26).

    ``db_schema`` and ``table_prefix`` scope the catalog inside a shared database, so several
    workspaces can use one database without interfering (``docs/17`` §6 E-03). The URL must not
    carry a password: configuration is stored in ``envloom.yaml``. Pass passwords per workspace
    through ``WorkspaceCredentials`` (or the driver's environment, e.g. ``PGPASSWORD``).
    """

    url: str = "sqlite:///{workspace}/catalog.sqlite"
    # Same patterns as envloom.catalog.tables (kept literal so config does not import SQLAlchemy).
    db_schema: str | None = Field(default=None, pattern=r"^[a-z_][a-z0-9_]{0,62}$")
    table_prefix: str = Field(default="", pattern=r"^([a-z][a-z0-9_]{0,23})?$")

    @field_validator("url")
    @classmethod
    def _no_password(cls, url: str) -> str:
        try:
            password = urlsplit(url).password
        except ValueError:
            password = None
        if password:
            raise ValueError(
                "backends.catalog.url must not contain a password (it would be stored in "
                "envloom.yaml); pass it per workspace via WorkspaceCredentials(catalog_options="
                "{'password': ...}) or the driver's environment (e.g. PGPASSWORD)"
            )
        return url


def _default_storage() -> BackendRef:
    return BackendRef(kind="local")


def _default_sandbox() -> BackendRef:
    return BackendRef(kind="harbor", options={"env": "docker"})


def _default_executor() -> BackendRef:
    return BackendRef(kind="inprocess", options={"max_workers": 8})


def _default_sinks() -> list[BackendRef]:
    return [BackendRef(kind="callback")]


class BackendsConfig(Record):
    """Pluggable infrastructure backends (``docs/17`` §2, D-25..D-29).

    The JSONL session log is always on and is not listed in ``sinks``.
    """

    storage: BackendRef = Field(default_factory=_default_storage)
    catalog: CatalogBackendConfig = Field(default_factory=CatalogBackendConfig)
    sandbox: BackendRef = Field(default_factory=_default_sandbox)
    executor: BackendRef = Field(default_factory=_default_executor)
    sinks: list[BackendRef] = Field(default_factory=_default_sinks)


class HarborConfig(Record):
    """Harbor integration settings (D-03)."""

    version: str = "0.27.0"  # pinned by spike S1 (docs/spikes/S1-harbor.md)


class OnboardingThresholds(Record):
    """Feasibility thresholds (``docs/03`` §3)."""

    clean_pass_rate: Probability = 0.99
    max_flaky_fraction: Probability = 0.05
    max_suite_runtime_s: float = Field(default=600.0, gt=0)
    max_hidden_runtime_s: float = Field(default=180.0, gt=0)
    min_tests: int = Field(default=300, ge=0)
    min_line_coverage: Probability = 0.70
    min_api_doc_coverage: Probability = 0.40
    loc_range: tuple[int, int] = (2000, 60000)


class SplitConfig(Record):
    """Visible/hidden test split settings."""

    visible_ratio: Probability = 0.5
    stratify_by: Literal["module", "none"] = "module"


class RenameConfig(Record):
    """Fork renaming (D-24)."""

    enabled: bool = True
    namespace_prefix: str = "acme_"


class ToggleConfig(Record):
    """A simple on/off switch."""

    enabled: bool = True


class OnboardingConfig(Record):
    """Repository onboarding settings (``docs/03``)."""

    auto_accept: bool = False
    flaky_reruns: int = Field(default=5, ge=1)
    split: SplitConfig = Field(default_factory=SplitConfig)
    thresholds: OnboardingThresholds = Field(default_factory=OnboardingThresholds)
    rename: RenameConfig = Field(default_factory=RenameConfig)
    llm_env_helper: ToggleConfig = Field(default_factory=ToggleConfig)
    holdout_fraction: Probability = 0.2


class LLMProviderConfig(Record):
    """Connection settings for one LLM provider. Keys are read from environment variables only.

    ``api`` selects the wire protocol: ``openai`` (OpenAI-compatible chat completions: OpenRouter,
    vLLM, gateways) or ``anthropic`` (Messages API). When omitted it is inferred: a provider named
    ``anthropic`` without a ``base_url`` uses ``anthropic``, everything else ``openai``. An empty
    ``api_key_env`` means the endpoint needs no key (e.g. a local vLLM server).
    """

    api_key_env: str
    base_url: str | None = None
    api: Literal["openai", "anthropic"] | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0)


class ModelPricing(Record):
    """Prices of one model in USD per million tokens, for budgets and dry runs (``docs/10``)."""

    input_per_mtok: float = Field(ge=0.0)
    output_per_mtok: float = Field(ge=0.0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0.0)


class LLMDefaults(Record):
    """Default model for LLM roles that do not name one."""

    provider: str = "openrouter"
    model: str = "anthropic/claude-haiku-5.5"
    max_tokens: int = Field(default=4096, ge=1)


class LLMCacheConfig(Record):
    """Record/replay cache mode (``docs/09`` §4)."""

    mode: Literal["record", "replay", "refresh"] = "record"


def _default_llm_providers() -> dict[str, LLMProviderConfig]:
    # OpenRouter is the default so one key covers Claude and open models (spike S3); a direct
    # Anthropic provider stays available for users who prefer it.
    return {
        "openrouter": LLMProviderConfig(
            api_key_env="OPENROUTER_API_KEY", base_url="https://openrouter.ai/api/v1"
        ),
        "anthropic": LLMProviderConfig(api_key_env="ANTHROPIC_API_KEY"),
    }


class LLMConfig(Record):
    """LLM usage settings (``docs/10``)."""

    providers: dict[str, LLMProviderConfig] = Field(default_factory=_default_llm_providers)
    defaults: LLMDefaults = Field(default_factory=LLMDefaults)
    cache: LLMCacheConfig = Field(default_factory=LLMCacheConfig)
    budget_usd: float = Field(default=10.0, ge=0.0)
    # Used when a provider does not report the cost of a call (OpenRouter does); keyed by model ID.
    pricing: dict[str, ModelPricing] = Field(default_factory=dict)


class DifficultyPriors(Record):
    """Prior scales of the IRT model (``docs/06`` §2.3)."""

    theta0_sd: float = Field(default=1.5, gt=0)
    tau_per_1k_steps: float = Field(default=1.0, ge=0)  # E1: docs/spikes/E1-simulated-students.md
    b_sd: float = Field(default=1.0, gt=0)
    repo_sd: float = Field(default=0.7, gt=0)
    task_sd: float = Field(default=0.3, ge=0)
    rollout_sd: float = Field(default=1.0, ge=0)


class BetaFallbackConfig(Record):
    """Per-task discounted Beta fallback (``docs/06`` §7)."""

    discount: Probability = 0.9


class DifficultyConfig(Record):
    """Difficulty model settings (``docs/06``)."""

    model: Literal["irt_v1"] = "irt_v1"
    load_fn: Literal["log", "linear", "none"] = "log"
    priors: DifficultyPriors = Field(default_factory=DifficultyPriors)
    quadrature_nodes: int = Field(default=8, ge=1)  # E1: 8 nodes match 16, half the refit time
    refit_every_unit_obs: int = Field(default=2000, ge=1)
    max_ece: Probability = 0.10
    beta_fallback: BetaFallbackConfig = Field(default_factory=BetaFallbackConfig)
    skill_groups: list[str] = Field(default_factory=list)


class NoveltyWeights(Record):
    """Novelty tier weights (``docs/07`` §4)."""

    reuse: float = Field(default=1.0, ge=0)
    new_variant: float = Field(default=1.3, ge=0)
    new_repo: float = Field(default=1.6, ge=0)
    unit_novelty: bool = True


class TeacherCaps(Record):
    """Hard caps (``docs/07`` §4)."""

    max_task_reuse: int = Field(default=4, ge=1)
    max_repo_share: Probability = 0.25
    window: int = Field(default=512, ge=1)
    explore_floor: Probability = 0.10


class HoldoutConfig(Record):
    """Overfitting detector settings (``docs/07`` §5)."""

    every_steps: int = Field(default=200, ge=1)
    probes: int = Field(default=16, ge=0)
    gap_tolerance_per_1k: float = Field(default=0.15, ge=0)
    explore_gain: float = Field(default=0.25, ge=0)
    min_repos_for_repo_holdout: int = Field(default=5, ge=1)  # fewer repos: hold out modules (D-33)


class PrefetchConfig(Record):
    """Prefetch buffer settings (``docs/07`` §7)."""

    per_repo: int = Field(default=4, ge=0)
    lookahead_steps: int = Field(default=100, ge=0)
    max_wait_s: float = Field(default=0.0, ge=0)


class DiversityWeights(Record):
    """Pairwise diversity penalties in batch selection (``docs/07`` §8)."""

    same_repo: float = Field(default=0.3, ge=0)
    same_module: float = Field(default=0.2, ge=0)
    unit_overlap: float = Field(default=0.5, ge=0)


class TeacherConfig(Record):
    """Teacher settings (``docs/07``)."""

    band: tuple[Probability, Probability] = (0.25, 0.75)
    group_size: int = Field(default=8, ge=1)
    objective: Literal["mixed_group", "variance", "frontier_eval", "sft_harvest"] = "mixed_group"
    info_bonus: float = Field(default=0.2, ge=0)
    cost_weight: float = Field(default=0.0, ge=0)
    candidates_per_slot: int = Field(default=20, ge=1)
    novelty: NoveltyWeights = Field(default_factory=NoveltyWeights)
    caps: TeacherCaps = Field(default_factory=TeacherCaps)
    # None derives the mix from ``goal`` and repo eligibility (docs/17 §4); a mapping overrides it.
    families_mix: dict[str, Probability] | None = None
    holdout: HoldoutConfig = Field(default_factory=HoldoutConfig)
    prefetch: PrefetchConfig = Field(default_factory=PrefetchConfig)
    diversity: DiversityWeights = Field(default_factory=DiversityWeights)

    @model_validator(mode="after")
    def _check_band(self) -> Self:
        if self.band[0] > self.band[1]:
            raise ValueError("teacher.band must be [low, high] with low <= high")
        if self.families_mix is not None and sum(self.families_mix.values()) <= 0:
            raise ValueError("teacher.families_mix must have a positive total weight")
        return self


class HttpConfig(Record):
    """Optional HTTP service settings (``docs/08`` §3)."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    token_env: str = "ENVLOOM_TOKEN"


class SessionBudgets(Record):
    """Session budgets (``docs/17`` §6 E-08); ``None`` means unlimited."""

    max_rollouts: int | None = Field(default=None, ge=0)
    """Stop proposing once this many rollouts were reported (all kinds, including infra errors)."""
    max_cost_usd: float | None = Field(default=None, ge=0)
    """Stop proposing once the reported ``usage.cost_usd`` adds up to this."""


class SessionConfig(Record):
    """Online session settings (``docs/08`` §1, ``docs/09`` §6)."""

    snapshot_every: int = Field(default=500, ge=1)
    """Write a snapshot after this many events (and on ``advance``/``close``)."""
    lease_ttl_s: float = Field(default=60.0, gt=0)
    """Lifetime of the single-writer lease; a heartbeat renews it every ``lease_ttl_s / 3``."""
    budgets: SessionBudgets = Field(default_factory=SessionBudgets)
    http: HttpConfig = Field(default_factory=HttpConfig)


class ReviewConfig(Record):
    """Human review sampling (``docs/11`` §3)."""

    sample_rate: Probability = 0.02


class ExportConfig(Record):
    """Export-time redundancy limits (``docs/11`` §6)."""

    max_tasks_per_unit: int = Field(default=3, ge=1)
    cluster_jaccard: Probability = 0.8


class SinkConfig(Record):
    """An optional metrics sink."""

    enabled: bool = False


class LoggingConfig(Record):
    """Logging and metrics sinks."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    wandb: SinkConfig = Field(default_factory=SinkConfig)
    mlflow: SinkConfig = Field(default_factory=SinkConfig)


class RunnerConfig(Record):
    """Rollout runner settings for offline calibration and batch generation (``docs/08`` §5)."""

    harness: Literal["builtin", "harbor"] = "builtin"
    """``builtin``: envloom's bash-tool agent on the workspace sandbox backend (any
    ``SandboxBackend``); ``harbor``: Harbor's agents through the ``harbor run`` CLI (local Docker
    or Harbor's cloud environments)."""
    max_concurrency: int = Field(default=4, ge=1)
    """Rollouts running at once (also bounded by ``resources.max_parallel_containers``)."""
    max_steps: int = Field(default=50, ge=1)
    """Step cap of the built-in agent when the profile sets no ``limits.max_steps``."""
    command_timeout_s: float = Field(default=180.0, gt=0)
    """Timeout of one agent command; the rollout's own timeout still applies."""
    max_observation_chars: int = Field(default=10_000, ge=200)
    """Command output shown to the model per step (head and tail kept, middle elided)."""
    max_format_errors: int = Field(default=3, ge=1)
    """Consecutive replies without exactly one command after which the agent stops."""
    max_tokens_per_step: int = Field(default=4096, ge=1)
    """``max_tokens`` of one model call (lowered near the profile's context limit)."""


class CalibrationConfig(Record):
    """Defaults of ``ws.calibrate`` / ``envloom calibrate`` (``docs/08`` §1, ``docs/13`` §2)."""

    n_tasks: int = Field(default=24, ge=1)
    """Tasks (variants) to run, spread over accepted repos and eligible families."""
    rollouts_per_task: int = Field(default=4, ge=1)
    """Rollouts per task; small groups keep calibration cheap (``docs/13`` §2)."""
    sizes: list[int] = Field(default_factory=lambda: [1, 2, 4], min_length=1)
    """Units per task, cycled over the anchors of each (repo, family) so difficulty is spread."""
    families: list[str] | None = None
    """Families to calibrate on; ``None``: every enabled family eligible for each repo."""
    budget_usd: float | None = Field(default=None, ge=0.0)
    """Budget of one calibration run; ``None`` means the caller must pass one."""


class WorkspacePathConfig(Record):
    """Workspace location: a local path or a storage URL such as ``s3://bucket/prefix`` (D-25)."""

    path: str = "./ws"


def _default_families() -> dict[str, dict[str, JsonValue]]:
    return {
        "bugfix": {"enabled": True},
        "testwrite": {"enabled": True},
        "reconstruct": {"enabled": True},
        "detect": {"enabled": False},
        "imported": {"enabled": True},
    }


class EnvloomConfig(Record):
    """Root configuration object. See ``docs/12-config-reference.md`` for every key."""

    schema_version: int = Field(default=1, ge=1)
    seed: int = Field(default=1337, ge=0)
    workspace: WorkspacePathConfig = Field(default_factory=WorkspacePathConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    goal: Goal = "general"
    """What training should improve; derives the task-family mix (``docs/17`` §4)."""
    harbor: HarborConfig = Field(default_factory=HarborConfig)
    onboarding: OnboardingConfig = Field(default_factory=OnboardingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    families: dict[str, dict[str, JsonValue]] = Field(default_factory=_default_families)
    difficulty: DifficultyConfig = Field(default_factory=DifficultyConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
