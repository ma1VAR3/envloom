"""Configuration models (``docs/12-config-reference.md``).

Defaults here are the normative defaults of the spec. Family-specific settings live under
``families.<name>`` as raw mappings and are validated by the family's own config model
(``Family.config_model()``), so the core never imports a family (dependency rule, ``docs/01`` §3).
"""

from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from envloom.schemas._base import Probability, Record

__all__ = [
    "DifficultyConfig",
    "EnvloomConfig",
    "ExportConfig",
    "HarborConfig",
    "LLMCacheConfig",
    "LLMConfig",
    "LLMDefaults",
    "LLMProviderConfig",
    "LoggingConfig",
    "OnboardingConfig",
    "OnboardingThresholds",
    "ResourcesConfig",
    "ReviewConfig",
    "SessionConfig",
    "TeacherConfig",
]


class ResourcesConfig(Record):
    """Local resource limits."""

    max_parallel_containers: int = Field(default=8, ge=1)
    max_parallel_cpu_jobs: int = Field(default=8, ge=1)
    docker_backend: str = "local"


class HarborConfig(Record):
    """Harbor integration settings (D-03)."""

    version: str | None = None  # pinned after spike S1 (Q-03)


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
    """Connection settings for one LLM provider. Keys are read from environment variables only."""

    api_key_env: str
    base_url: str | None = None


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


class DifficultyPriors(Record):
    """Prior scales of the IRT model (``docs/06`` §2.3)."""

    theta0_sd: float = Field(default=1.5, gt=0)
    tau_per_1k_steps: float = Field(default=0.05, ge=0)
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
    quadrature_nodes: int = Field(default=16, ge=1)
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
    families_mix: dict[str, Probability] = Field(default_factory=lambda: {"bugfix": 1.0})
    holdout: HoldoutConfig = Field(default_factory=HoldoutConfig)
    prefetch: PrefetchConfig = Field(default_factory=PrefetchConfig)
    diversity: DiversityWeights = Field(default_factory=DiversityWeights)

    @model_validator(mode="after")
    def _check_band(self) -> Self:
        if self.band[0] > self.band[1]:
            raise ValueError("teacher.band must be [low, high] with low <= high")
        return self


class HttpConfig(Record):
    """Optional HTTP service settings (``docs/08`` §3)."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    token_env: str = "ENVLOOM_TOKEN"


class SessionConfig(Record):
    """Online session settings."""

    snapshot_every: int = Field(default=500, ge=1)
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


class WorkspacePathConfig(Record):
    """Workspace location."""

    path: str = "./ws"


def _default_families() -> dict[str, dict[str, JsonValue]]:
    return {
        "bugfix": {"enabled": True},
        "detect": {"enabled": False},
        "imported": {"enabled": True},
    }


class EnvloomConfig(Record):
    """Root configuration object. See ``docs/12-config-reference.md`` for every key."""

    schema_version: int = Field(default=1, ge=1)
    seed: int = Field(default=1337, ge=0)
    workspace: WorkspacePathConfig = Field(default_factory=WorkspacePathConfig)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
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
