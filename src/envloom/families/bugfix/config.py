"""Configuration and knob models of the ``bugfix`` family (``docs/12`` ``families.bugfix``)."""

from typing import Literal

from pydantic import Field, model_validator

from envloom.mutation.operators import OPERATORS
from envloom.schemas._base import Probability, Record

__all__ = [
    "AgentResources",
    "AssetBuildConfig",
    "BugfixConfig",
    "BugfixKnobs",
    "EnvironmentConfig",
    "GroundingJudgesConfig",
    "LLMRoleToggle",
    "NaturalizeConfig",
    "NaturalizeRoleConfig",
    "RewardConfig",
    "VerifierResources",
]

#: Version of the family's materialization and verifier semantics (part of variant IDs).
BUGFIX_VERSION = "1"


class SourcesConfig(Record):
    """Unit sources (``docs/05`` §1.1)."""

    ast_mutation: bool = True
    llm_authored: bool = False
    history_revert: bool = False


class NaturalizeConfig(Record):
    """Naturalization behavior (``docs/05`` §1.2 step 6)."""

    enabled: bool = True
    keep_raw_on_fail: bool = False
    """Keep the raw mutant when naturalization is rejected (else drop the unit)."""


class ConstraintsConfig(Record):
    """Variant constraints (``docs/04`` §6)."""

    min_units: int = Field(default=1, ge=1)
    max_units: int = Field(default=60, ge=1)
    max_hidden_fraction: Probability = 1.0
    require_visible: int = Field(default=0, ge=0)


class KnobValuesConfig(Record):
    """Allowed knob values the teacher may choose from."""

    stated_count: list[bool] = Field(default_factory=lambda: [False, True])
    hint_level: list[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    decoys: list[int] = Field(default_factory=lambda: [0, 1, 2])


class RewardConfig(Record):
    """Reward settings (``docs/05`` §4 step 6)."""

    default_mode: Literal["binary", "fraction", "vector"] = "binary"
    fraction_regression_penalty: float = Field(default=0.0, ge=0.0)
    infra_error_reward: float = 0.0


class VerifierResources(Record):
    """Verifier container resources and timeouts."""

    per_test_timeout_s: int = Field(default=60, ge=1)
    total_timeout_s: int = Field(default=1200, ge=10)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)


class AgentResources(Record):
    """Agent container resources (``task.toml`` ``[environment]``/``[agent]``)."""

    timeout_s: int = Field(default=10800, ge=1)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)
    network_mode: Literal["public", "no-network", "allowlist"] = "public"
    """Installed agents call their model API from inside the container [DEFAULT ``public``]."""
    allowed_hosts: list[str] = Field(default_factory=list)


class LLMRoleToggle(Record):
    """A Tier-1/2 role that can be switched on (``docs/10`` §2)."""

    enabled: bool = False
    model: str | None = None
    provider: str = "openrouter"


class GroundingJudgesConfig(Record):
    """Two-judge grounding audit of hidden-only units (D-17)."""

    enabled: bool = True
    models: list[str] = Field(
        default_factory=lambda: ["anthropic/claude-haiku-5.5", "qwen/qwen3.8-27b"]
    )
    provider: str = "openrouter"
    require_agreement: bool = True
    max_passages: int = Field(default=8, ge=1)


class NaturalizeRoleConfig(Record):
    """LLM settings of the naturalization role."""

    enabled: bool = True
    model: str = "anthropic/claude-sonnet-5.5"
    provider: str = "openrouter"


class BugfixLLMConfig(Record):
    """Per-role LLM toggles of the family (``docs/10`` §2)."""

    grounding_judges: GroundingJudgesConfig = Field(default_factory=GroundingJudgesConfig)
    naturalize: NaturalizeRoleConfig = Field(default_factory=NaturalizeRoleConfig)
    instruction_variants: LLMRoleToggle = Field(default_factory=LLMRoleToggle)
    probe_feature: LLMRoleToggle = Field(default_factory=LLMRoleToggle)
    author_units: LLMRoleToggle = Field(default_factory=LLMRoleToggle)
    reward_judge: LLMRoleToggle = Field(default_factory=LLMRoleToggle)


class AssetBuildConfig(Record):
    """Asset-build limits [DEFAULT]; they bound sandbox time per repository."""

    max_candidates_per_function: int = Field(default=6, ge=1)
    """Raw mutants tested per function (sampled round-robin over operators)."""
    max_units_per_function: int = Field(default=3, ge=1)
    """Validated bug units kept per function (a variant uses at most one per function)."""
    max_functions: int | None = Field(default=None, ge=1)
    """Limit the number of functions considered (sampled deterministically)."""
    qualnames: list[str] | None = None
    """Only consider these functions (``file::qualname`` or bare qualname)."""
    decoys: bool = True
    """Also build decoy units (semantics-preserving rewrites, ``docs/05`` §2)."""
    batch_timeout_s: int = Field(default=600, ge=10)
    """Timeout of one pytest invocation at build time."""
    build_per_test_timeout_s: int | None = Field(default=None, ge=1)
    """Per-test timeout at build time. ``None`` derives it from the clean baseline run:
    ``max(build_timeout_min_s, build_timeout_factor * clean-suite seconds)``, capped at
    ``verifier.per_test_timeout_s``. A mutant whose covering run reaches it is rejected as
    ``timeout`` (looping mutants otherwise cost a full verifier timeout per test)."""
    build_timeout_factor: float = Field(default=5.0, gt=0)
    """Multiple of the clean-suite duration used for the derived build-time timeout."""
    build_timeout_min_s: int = Field(default=10, ge=1)
    """Lower bound of the derived build-time timeout."""
    min_api_doc_coverage: Probability = 0.2
    """Below this, hidden-only units are not expected (eligibility note, ``docs/17`` §4)."""


class EnvironmentConfig(Record):
    """How task images are built.

    By default the task Dockerfiles start ``FROM`` the repository's onboarding image. Setting
    ``base_image`` instead starts from a public Python image and installs ``pip_install``; used
    for fixture repositories and for repositories without a pushed image.
    """

    base_image: str | None = None
    pip_install: list[str] = Field(default_factory=list)


class InteractionConfig(Record):
    """What to do with units masked by others in a variant (``docs/05`` §2)."""

    check: bool = True
    on_masked: Literal["drop", "reject"] = "drop"


class BugfixConfig(Record):
    """``families.bugfix`` (``docs/12``)."""

    enabled: bool = True
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    operators: list[str] = Field(default_factory=lambda: list(OPERATORS))
    allow_ungrounded_hidden: bool = False
    naturalize: NaturalizeConfig = Field(default_factory=NaturalizeConfig)
    constraints: ConstraintsConfig = Field(default_factory=ConstraintsConfig)
    knobs: KnobValuesConfig = Field(default_factory=KnobValuesConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    size_presets: dict[str, int] = Field(
        default_factory=lambda: {
            "XS": 1,
            "S": 3,
            "M": 6,
            "L": 12,
            "XL": 20,
            "XXL": 30,
            "XXXL": 40,
        }
    )
    verifier: VerifierResources = Field(default_factory=VerifierResources)
    agent: AgentResources = Field(default_factory=AgentResources)
    llm: BugfixLLMConfig = Field(default_factory=BugfixLLMConfig)
    assets: AssetBuildConfig = Field(default_factory=AssetBuildConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    interaction: InteractionConfig = Field(default_factory=InteractionConfig)

    @model_validator(mode="after")
    def _check_operators(self) -> "BugfixConfig":
        unknown = sorted(set(self.operators) - set(OPERATORS))
        if unknown:
            raise ValueError(f"unknown mutation operators {unknown}; known: {list(OPERATORS)}")
        return self


class BugfixKnobs(Record):
    """Knobs of a bugfix variant (``docs/05`` §2)."""

    stated_count: bool = False
    """State the exact number of regressions in the instruction (easier when true)."""
    hint_level: int = Field(default=0, ge=0, le=3)
    """0 none; 1 affected modules; 2 affected functions; 3 failing tests and doc quotes."""
    decoys: int = Field(default=0, ge=0, le=20)
    """Number of decoy units in the variant (suspicious-looking but correct code)."""
