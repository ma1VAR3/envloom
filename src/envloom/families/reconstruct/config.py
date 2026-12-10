"""Configuration and knobs of the ``reconstruct`` family (``docs/19``, ``docs/12``)."""

from typing import Literal

from pydantic import Field

from envloom.families._common.cst import StubStyle
from envloom.schemas._base import Record

__all__ = [
    "KeepTestsVisible",
    "ReconstructAgentConfig",
    "ReconstructConfig",
    "ReconstructConstraints",
    "ReconstructKnobChoices",
    "ReconstructKnobs",
    "ReconstructRewardConfig",
    "ReconstructVerifierConfig",
]

KeepTestsVisible = Literal["all", "partial", "none"]


class ReconstructKnobs(Record):
    """Knobs of one variant. ``n`` is the spec's unit count, not a knob value."""

    keep_docstring: bool = True
    keep_tests_visible: KeepTestsVisible = "partial"
    stub_style: StubStyle = "raise"
    hint_level: int = Field(default=1, ge=0, le=2)


def _all_visibility() -> list[KeepTestsVisible]:
    return ["all", "partial", "none"]


def _all_stub_styles() -> list[StubStyle]:
    return ["raise", "pass", "delete"]


class ReconstructKnobChoices(Record):
    """Values the teacher may use for each knob (``families.reconstruct.knobs``)."""

    keep_docstring: list[bool] = Field(default_factory=lambda: [True, False])
    keep_tests_visible: list[KeepTestsVisible] = Field(default_factory=_all_visibility)
    stub_style: list[StubStyle] = Field(default_factory=_all_stub_styles)
    hint_level: list[int] = Field(default_factory=lambda: [0, 1, 2])


class ReconstructConstraints(Record):
    """Unit-count limits and the trivial-body threshold."""

    min_units: int = Field(default=1, ge=1)
    max_units: int = Field(default=20, ge=1)
    min_body_statements: int = Field(default=3, ge=1)
    max_per_module: int | None = Field(default=None, ge=1)


class ReconstructVerifierConfig(Record):
    """Verifier limits and resources."""

    per_test_timeout_s: float = Field(default=60.0, gt=0)
    total_timeout_s: float = Field(default=1200.0, gt=0)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)


class ReconstructAgentConfig(Record):
    """Agent-phase limits and resources."""

    timeout_s: float = Field(default=10800.0, gt=0)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)


class ReconstructRewardConfig(Record):
    """Reward settings."""

    default_mode: Literal["binary", "fraction"] = "binary"
    infra_error_reward: float = 0.0


class ReconstructConfig(Record):
    """``families.reconstruct`` settings."""

    enabled: bool = True
    knobs: ReconstructKnobChoices = Field(default_factory=ReconstructKnobChoices)
    constraints: ReconstructConstraints = Field(default_factory=ReconstructConstraints)
    include_dunders: bool = False
    """Dunder methods are excluded by default (``docs/19`` §1)."""
    reward: ReconstructRewardConfig = Field(default_factory=ReconstructRewardConfig)
    verifier: ReconstructVerifierConfig = Field(default_factory=ReconstructVerifierConfig)
    agent: ReconstructAgentConfig = Field(default_factory=ReconstructAgentConfig)
    base_image: str | None = None
    """Override the image tasks build ``FROM`` (default: the repository image)."""
    build_test_timeout_s: float = Field(default=300.0, gt=0)
    """Timeout of one validation pytest run while building units."""
    build_batch_size: int = Field(default=50, ge=1)
    """Validation jobs per sandbox container."""
    build_per_test_timeout_s: float | None = Field(default=None, gt=0)
    """Per-test timeout while building units; ``None`` derives it from the clean run of the
    covering tests (``max(10 s, 5 x clean time)``, capped at the verifier's per-test timeout)."""
    build_workers: int = Field(default=4, ge=1)
    """Validation containers running at once."""
    max_functions: int | None = Field(default=None, ge=1)
    """Limit the number of candidate functions per repository (sampled deterministically)."""
