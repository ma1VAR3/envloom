"""Configuration and knobs of the ``testwrite`` family (``docs/18``, ``docs/12``)."""

from typing import Literal

from pydantic import Field, field_validator

from envloom.schemas._base import Probability, Record

__all__ = [
    "DEFAULT_OPERATORS",
    "ExistingTests",
    "Scope",
    "TestwriteAgentConfig",
    "TestwriteConfig",
    "TestwriteKnobChoices",
    "TestwriteKnobs",
    "TestwriteVerifierConfig",
    "Visibility",
]

Scope = Literal["function", "class", "module"]
Visibility = Literal["white_box", "black_box"]
ExistingTests = Literal["none", "partial", "full_minus_scope"]

#: Mutation operators (same names as the bugfix family, ``docs/12``).
DEFAULT_OPERATORS = (
    "cmp_swap",
    "bool_swap",
    "off_by_one",
    "const_change",
    "negate_cond",
    "drop_branch",
    "drop_stmt",
    "swap_args",
    "exc_change",
    "wrong_return",
    "iter_change",
    "fmt_change",
)


class TestwriteKnobs(Record):
    """Knobs of one variant. ``n`` is the spec's unit count, not a knob value."""

    __test__ = False

    scope: Scope = "module"
    visibility: Visibility = "white_box"
    existing_tests: ExistingTests = "full_minus_scope"
    hint_level: int = Field(default=1, ge=0, le=2)
    pass_threshold: Probability = 0.8


def _scopes() -> list[Scope]:
    return ["function", "class", "module"]


def _visibilities() -> list[Visibility]:
    return ["white_box", "black_box"]


def _existing() -> list[ExistingTests]:
    return ["none", "partial", "full_minus_scope"]


class TestwriteKnobChoices(Record):
    """Values the teacher may use for each knob (``families.testwrite.knobs``)."""

    __test__ = False

    scope: list[Scope] = Field(default_factory=_scopes)
    visibility: list[Visibility] = Field(default_factory=_visibilities)
    existing_tests: list[ExistingTests] = Field(default_factory=_existing)
    hint_level: list[int] = Field(default_factory=lambda: [0, 1, 2])


class TestwriteVerifierConfig(Record):
    """Verifier limits and resources."""

    __test__ = False

    per_test_timeout_s: float = Field(default=60.0, gt=0)
    total_timeout_s: float = Field(default=1200.0, gt=0)
    min_mutant_timeout_s: float = Field(default=10.0, gt=0)
    """A mutant run may take ``max(min_mutant_timeout_s, 10 x clean run)``."""
    fast_clean_run_s: float = Field(default=20.0, gt=0)
    """Timeouts count as kills only if the clean run took at most this long (``docs/18`` §3)."""
    max_workers: int = Field(default=4, ge=1)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)


class TestwriteAgentConfig(Record):
    """Agent-phase limits and resources."""

    __test__ = False

    timeout_s: float = Field(default=10800.0, gt=0)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    storage_mb: int = Field(default=10240, ge=256)


class TestwriteConfig(Record):
    """``families.testwrite`` settings."""

    __test__ = False

    enabled: bool = True
    knobs: TestwriteKnobChoices = Field(default_factory=TestwriteKnobChoices)
    pass_threshold: Probability = 0.8
    """Default of the ``pass_threshold`` knob (binary reward mode)."""
    output_dir: str = "tests/generated"
    operators: list[str] = Field(default_factory=lambda: list(DEFAULT_OPERATORS))
    max_mutants_per_function: int = Field(default=5, ge=1)
    min_units: int = Field(default=1, ge=1)
    max_units: int = Field(default=200, ge=1)
    default_mode: Literal["fraction", "binary"] = "fraction"
    infra_error_reward: float = 0.0
    verifier: TestwriteVerifierConfig = Field(default_factory=TestwriteVerifierConfig)
    agent: TestwriteAgentConfig = Field(default_factory=TestwriteAgentConfig)
    base_image: str | None = None
    """Override the image tasks build ``FROM`` (default: the repository image)."""
    build_test_timeout_s: float = Field(default=300.0, gt=0)
    build_batch_size: int = Field(default=50, ge=1)
    build_per_test_timeout_s: float | None = Field(default=None, gt=0)
    """Per-test timeout while building units; ``None`` derives it from the clean run of the
    covering tests (``max(10 s, 5 x clean time)``, capped at the verifier's per-test timeout)."""
    build_workers: int = Field(default=4, ge=1)
    """Validation containers running at once."""
    max_functions: int | None = Field(default=None, ge=1)
    """Limit the number of candidate functions per repository (sampled deterministically)."""

    @field_validator("output_dir")
    @classmethod
    def _relative(cls, value: str) -> str:
        parts = value.strip("/").split("/")
        if value.startswith("/") or ".." in parts or not value.strip("/"):
            raise ValueError("output_dir must be a relative path inside the repository")
        return value.strip("/")
