"""The ``reconstruct`` family plugin (``docs/19``, D-35)."""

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
    VariantConstraints,
)
from envloom.families.composition import AllUnitsRule, FractionRule
from envloom.families.reconstruct.assets import build_reconstruct_assets
from envloom.families.reconstruct.config import ReconstructConfig, ReconstructKnobs
from envloom.families.reconstruct.gates import (
    DeterminismGate,
    LeakScanGate,
    NopGate,
    ObservabilityGate,
    OracleGate,
)
from envloom.families.reconstruct.materialize import materialize_reconstruct
from envloom.schemas._base import Knobs, KnobValue, RewardMode
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantOrigin, VariantSpec
from envloom.schemas.verifier import VerifierOutput

__all__ = ["KNOB_ORDER", "ReconstructFamily"]

#: Knob values ordered from easiest to hardest (neighbors move one step).
KNOB_ORDER: dict[str, list[KnobValue]] = {
    "keep_docstring": [True, False],
    "keep_tests_visible": ["all", "partial", "none"],
    "stub_style": ["raise", "pass", "delete"],
    "hint_level": [2, 1, 0],
}


class ReconstructFamily:
    """Re-implement functions whose bodies were removed, graded by the repo's own tests."""

    name = "reconstruct"
    version = "0.1.0"

    def __init__(self, config: ReconstructConfig | None = None) -> None:
        self._config = config or ReconstructConfig()

    # --- configuration ---
    def config_model(self) -> type[BaseModel]:
        """``families.reconstruct`` settings."""
        return ReconstructConfig

    # --- assets ---
    def eligible(self, repo: RepoProfile) -> tuple[bool, str]:
        """Needs functions, a test suite and per-test coverage; prose docs are not required."""
        if repo.functions.count == 0:
            return False, "no functions in the function index"
        if repo.tests.total == 0:
            return False, "repository has no tests"
        if not repo.coverage.per_test_contexts:
            return False, "coverage map lacks per-test contexts"
        return True, "ok"

    def build_assets(self, repo: RepoProfile, ctx: BuildContext) -> AssetPoolSummary:
        """Find removable functions and validate their killing sets (``docs/19`` §1)."""
        return build_reconstruct_assets(self.name, self.version, repo, ctx)

    # --- variant space ---
    def knob_schema(self) -> type[BaseModel]:
        """Knob model; the unit count ``n`` is the size of the spec's unit set."""
        return ReconstructKnobs

    def knob_directions(self) -> Mapping[str, KnobDirection]:
        """Difficulty direction of each knob (bools and literals ordered as in the knob model)."""
        return {
            "keep_docstring": "harder_down",
            "keep_tests_visible": "harder_up",  # all -> partial -> none
            "stub_style": "harder_up",
            "hint_level": "harder_down",
        }

    def constraints(self) -> VariantConstraints:
        """1..20 units by default, one per function (exclusivity key = qualname)."""
        c = self._config.constraints
        return VariantConstraints(min_units=c.min_units, max_units=c.max_units)

    def composition(self, reward_mode: RewardMode) -> CompositionRule:
        """``all`` for binary, ``fraction`` for fraction."""
        if reward_mode == "binary":
            return AllUnitsRule()
        if reward_mode == "fraction":
            return FractionRule()
        raise ValueError(f"reconstruct does not support reward mode {reward_mode!r}")

    def unit_features(self, unit: Unit) -> Mapping[str, float | int | str | bool]:
        """Features recorded at build time."""
        return dict(unit.features)

    # --- materialization ---
    def materialize(
        self, spec: VariantSpec, out_dir: Path, ctx: MaterializeContext
    ) -> MaterializeResult:
        """Write the Harbor task for ``spec`` (deterministic, no code execution)."""
        materialize_reconstruct(self.name, self.version, spec, out_dir, ctx)
        cfg = ReconstructConfig.model_validate(dict(ctx.family_config))
        return MaterializeResult(
            spec=spec, task_dir=out_dir, reward_modes=_modes(cfg.reward.default_mode)
        )

    def gates(self) -> Sequence[Gate]:
        """Oracle 1, nop 0, determinism, per-unit observability and leak scan."""
        return [OracleGate(), NopGate(), DeterminismGate(), ObservabilityGate(), LeakScanGate()]

    # --- outcomes ---
    def reward_modes(self) -> Sequence[RewardMode]:
        """Configured default first."""
        return _modes(self._config.reward.default_mode)

    def parse_results(self, verifier_output_dir: Path) -> VerifierOutput:
        """Read ``units.json``."""
        return VerifierOutput.model_validate_json(
            (verifier_output_dir / "units.json").read_text(encoding="utf-8")
        )

    # --- helpers ---
    def neighbors(self, spec: VariantSpec) -> Sequence[Neighbor]:
        """One-step knob moves and single-unit removals."""
        knobs = ReconstructKnobs.model_validate(spec.knobs).model_dump()
        out = [
            Neighbor(move=move, spec=_derive(spec, spec.unit_ids, {**spec.knobs, name: value}))
            for name, value, move in _knob_moves(knobs)
        ]
        if len(spec.unit_ids) > self._config.constraints.min_units:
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
        k = ReconstructKnobs.model_validate(knobs if knobs is not None else spec.knobs)
        return (
            f"reconstruct {len(spec.unit_ids)} function(s) in {spec.repo_id}: "
            f"stub={k.stub_style}, docstring={'kept' if k.keep_docstring else 'removed'}, "
            f"tests_visible={k.keep_tests_visible}, hints={k.hint_level}"
        )


def _modes(default: RewardMode) -> list[RewardMode]:
    return [default, *(m for m in ("binary", "fraction") if m != default)]


def _knob_moves(knobs: Mapping[str, object]) -> list[tuple[str, KnobValue, str]]:
    moves = []
    for name, order in KNOB_ORDER.items():
        value = knobs[name]
        i = order.index(value)  # type: ignore[arg-type]  # validated knob value
        for j in (i - 1, i + 1):
            if 0 <= j < len(order):
                moves.append((name, order[j], f"{name}:{value}->{order[j]}"))
    return moves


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
