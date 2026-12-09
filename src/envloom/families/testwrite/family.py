"""The ``testwrite`` family plugin (``docs/18``, D-35)."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from envloom.families.base import (
    AssetPoolSummary,
    BuildContext,
    CompositionRule,
    Gate,
    KnobDirection,
    MaterializeContext,
    MaterializeResult,
    Neighbor,
    RewardDistribution,
    VariantConstraints,
)
from envloom.families.composition import FractionRule, poisson_binomial
from envloom.families.testwrite.assets import build_testwrite_assets
from envloom.families.testwrite.config import TestwriteConfig, TestwriteKnobs
from envloom.families.testwrite.gates import (
    BudgetGate,
    DeterminismGate,
    LeakScanGate,
    NopGate,
    OracleGate,
    RewriteGate,
)
from envloom.families.testwrite.materialize import materialize_testwrite
from envloom.mutation.base import MutantGenerator
from envloom.schemas._base import Knobs, KnobValue, RewardMode
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantOrigin, VariantSpec
from envloom.schemas.verifier import VerifierOutput

__all__ = ["KNOB_ORDER", "TestwriteFamily", "ThresholdFractionRule"]

#: Knob values ordered from easiest to hardest (neighbors move one step).
KNOB_ORDER: dict[str, list[KnobValue]] = {
    "visibility": ["white_box", "black_box"],
    "existing_tests": ["full_minus_scope", "partial", "none"],
    "hint_level": [2, 1, 0],
}


class ThresholdFractionRule:
    """Binary reward: success iff at least ``ceil(pass_threshold * n)`` units are killed."""

    name = "threshold_fraction"

    def __init__(self, default_threshold: float = 0.8) -> None:
        self.default_threshold = default_threshold

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """Poisson-binomial tail at the threshold."""
        raw = knobs.get("pass_threshold", self.default_threshold)
        threshold = float(raw) if isinstance(raw, int | float) else self.default_threshold
        n = len(unit_success)
        k = math.ceil(threshold * n - 1e-9)
        pmf = poisson_binomial(unit_success)
        return RewardDistribution.bernoulli(min(1.0, max(0.0, sum(pmf[k:]))))


class TestwriteFamily:
    """Write tests for a scope; reward = share of held-out mutants the tests kill."""

    __test__ = False

    name = "testwrite"
    version = "0.1.0"

    def __init__(
        self, config: TestwriteConfig | None = None, generator: MutantGenerator | None = None
    ) -> None:
        self._config = config or TestwriteConfig()
        self._generator = generator

    # --- configuration ---
    def config_model(self) -> type[BaseModel]:
        """``families.testwrite`` settings."""
        return TestwriteConfig

    # --- assets ---
    def eligible(self, repo: RepoProfile) -> tuple[bool, str]:
        """Needs functions, a passing test suite and per-test coverage; no prose docs needed."""
        if repo.functions.count == 0:
            return False, "no functions in the function index"
        if repo.tests.total == 0:
            return False, "repository has no tests"
        if not repo.coverage.per_test_contexts:
            return False, "coverage map lacks per-test contexts"
        return True, "ok"

    def build_assets(self, repo: RepoProfile, ctx: BuildContext) -> AssetPoolSummary:
        """Generate and validate held-out mutants (``docs/18`` §1)."""
        return build_testwrite_assets(self.name, self.version, repo, ctx, self._generator)

    # --- variant space ---
    def knob_schema(self) -> type[BaseModel]:
        """Knob model; the unit count ``n`` is the size of the spec's unit set."""
        return TestwriteKnobs

    def knob_directions(self) -> Mapping[str, KnobDirection]:
        """Difficulty direction of each knob (literals ordered as in the knob model)."""
        return {
            "scope": "harder_up",
            "visibility": "harder_up",
            "existing_tests": "harder_down",
            "hint_level": "harder_down",
            "pass_threshold": "harder_up",
        }

    def constraints(self) -> VariantConstraints:
        """Unit-count limits; units share one scope (checked at materialization)."""
        return VariantConstraints(
            min_units=self._config.min_units, max_units=self._config.max_units
        )

    def composition(self, reward_mode: RewardMode) -> CompositionRule:
        """``fraction`` for fraction mode, a threshold tail for binary mode."""
        if reward_mode == "fraction":
            return FractionRule()
        if reward_mode == "binary":
            return ThresholdFractionRule(self._config.pass_threshold)
        raise ValueError(f"testwrite does not support reward mode {reward_mode!r}")

    def unit_features(self, unit: Unit) -> Mapping[str, float | int | str | bool]:
        """Features recorded at build time."""
        return dict(unit.features)

    # --- materialization ---
    def materialize(
        self, spec: VariantSpec, out_dir: Path, ctx: MaterializeContext
    ) -> MaterializeResult:
        """Write the Harbor task for ``spec`` (deterministic, no code execution)."""
        materialize_testwrite(self.name, self.version, spec, out_dir, ctx)
        cfg = TestwriteConfig.model_validate(dict(ctx.family_config))
        return MaterializeResult(spec=spec, task_dir=out_dir, reward_modes=_modes(cfg.default_mode))

    def gates(self) -> Sequence[Gate]:
        """Oracle, nop, determinism, rewrite, budget and leak-scan gates (``docs/18`` §5)."""
        return [
            OracleGate(),
            NopGate(),
            DeterminismGate(),
            RewriteGate(),
            BudgetGate(),
            LeakScanGate(),
        ]

    # --- outcomes ---
    def reward_modes(self) -> Sequence[RewardMode]:
        """Configured default first (``fraction`` unless configured otherwise)."""
        return _modes(self._config.default_mode)

    def parse_results(self, verifier_output_dir: Path) -> VerifierOutput:
        """Read ``units.json``."""
        return VerifierOutput.model_validate_json(
            (verifier_output_dir / "units.json").read_text(encoding="utf-8")
        )

    # --- helpers ---
    def neighbors(self, spec: VariantSpec) -> Sequence[Neighbor]:
        """One-step knob moves, widening the scope to the module, and single-unit removals."""
        knobs = TestwriteKnobs.model_validate(
            {"pass_threshold": self._config.pass_threshold, **spec.knobs}
        ).model_dump()
        out = []
        for name, order in KNOB_ORDER.items():
            value = knobs[name]
            i = order.index(value)
            for j in (i - 1, i + 1):
                if 0 <= j < len(order):
                    out.append(
                        Neighbor(
                            move=f"{name}:{value}->{order[j]}",
                            spec=_derive(spec, spec.unit_ids, {**spec.knobs, name: order[j]}),
                        )
                    )
        if knobs["scope"] != "module":
            out.append(
                Neighbor(
                    move=f"scope:{knobs['scope']}->module",
                    spec=_derive(spec, spec.unit_ids, {**spec.knobs, "scope": "module"}),
                )
            )
        if len(spec.unit_ids) > self._config.min_units:
            out += [
                Neighbor(
                    move=f"drop:{uid}",
                    spec=_derive(spec, [u for u in spec.unit_ids if u != uid], spec.knobs),
                )
                for uid in spec.unit_ids
            ]
        return out

    def describe(self, spec: VariantSpec, knobs: Knobs | None = None) -> str:
        """One-line description for reports."""
        k = TestwriteKnobs.model_validate(
            {"pass_threshold": self._config.pass_threshold, **(knobs or spec.knobs)}
        )
        return (
            f"testwrite {len(spec.unit_ids)} mutant(s) in {spec.repo_id}: scope={k.scope}, "
            f"{k.visibility}, existing_tests={k.existing_tests}, hints={k.hint_level}, "
            f"threshold={k.pass_threshold}"
        )


def _modes(default: RewardMode) -> list[RewardMode]:
    return [default, *(m for m in ("fraction", "binary") if m != default)]


def _derive(
    spec: VariantSpec, unit_ids: Sequence[str], knobs: Mapping[str, KnobValue]
) -> VariantSpec:
    return VariantSpec.create(
        repo_id=spec.repo_id,
        repo_asset_version=spec.repo_asset_version,
        family=spec.family,
        family_version=spec.family_version,
        unit_ids=unit_ids,
        knobs=knobs,
        origin=VariantOrigin(reason="neighbor"),
    )
