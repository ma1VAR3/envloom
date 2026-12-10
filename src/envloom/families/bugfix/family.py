"""The ``bugfix`` family plugin (``docs/05``): find and fix planted, documented regressions."""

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
from envloom.families.bugfix.assets import build_bugfix_assets
from envloom.families.bugfix.config import BUGFIX_VERSION, BugfixConfig, BugfixKnobs
from envloom.families.bugfix.gates import BugfixLeakGate, PartialOracleGate, UnitNopGate
from envloom.families.bugfix.materializer import materialize_bugfix
from envloom.families.composition import AllUnitsRule, FractionRule
from envloom.schemas._base import Knobs, RewardMode
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.schemas.verifier import VerifierOutput

__all__ = ["Bugfix"]


class Bugfix:
    """Find-and-fix planted regressions (``docs/05``).

    Args:
        config: Family configuration; defaults to ``BugfixConfig()``. Build and materialize
            calls validate ``ctx.family_config`` instead when it is non-empty, so one registered
            instance serves many workspaces.
    """

    name = "bugfix"
    version = BUGFIX_VERSION

    def __init__(self, config: BugfixConfig | None = None) -> None:
        self.config = config or BugfixConfig()

    def _cfg(self, raw: Mapping[str, object]) -> BugfixConfig:
        return BugfixConfig.model_validate(dict(raw)) if raw else self.config

    # --- configuration ---
    def config_model(self) -> type[BaseModel]:
        """``families.bugfix`` schema."""
        return BugfixConfig

    # --- assets ---
    def eligible(self, repo: RepoProfile) -> tuple[bool, str]:
        """Needs tests and functions; hidden-only units additionally need prose docs."""
        if repo.tests.total == 0:
            return False, "no tests"
        if repo.functions.count == 0:
            return False, "no functions"
        if repo.coverage.line_rate <= 0.0:
            return False, "no test coverage"
        if repo.docs.api_doc_coverage < self.config.assets.min_api_doc_coverage:
            return True, (
                f"eligible; api_doc_coverage {repo.docs.api_doc_coverage:.2f} is low, so units "
                "will be mostly visible-detectable"
            )
        return True, "eligible"

    def build_assets(self, repo: RepoProfile, ctx: BuildContext) -> AssetPoolSummary:
        """Build or resume the asset pool (``docs/05`` §1)."""
        return build_bugfix_assets(repo, ctx, self._cfg(ctx.family_config))

    # --- variant space ---
    def knob_schema(self) -> type[BaseModel]:
        """Knob model: ``stated_count``, ``hint_level``, ``decoys``."""
        return BugfixKnobs

    def knob_directions(self) -> Mapping[str, KnobDirection]:
        """``stated_count``/``hint_level`` make tasks easier when raised; ``decoys`` harder."""
        return {"stated_count": "harder_down", "hint_level": "harder_down", "decoys": "harder_up"}

    def constraints(self) -> VariantConstraints:
        """Constraints from the configured ``constraints`` block."""
        c = self.config.constraints
        return VariantConstraints(
            min_units=c.min_units,
            max_units=c.max_units,
            max_hidden_fraction=c.max_hidden_fraction,
            require_visible=c.require_visible,
        )

    def composition(self, reward_mode: RewardMode) -> CompositionRule:
        """``binary`` → all units; ``fraction``/``vector`` → mean unit success."""
        if reward_mode == "binary":
            return AllUnitsRule()
        if reward_mode in ("fraction", "vector"):
            return FractionRule()
        raise ValueError(f"unsupported reward mode {reward_mode!r}")

    def unit_features(self, unit: Unit) -> Mapping[str, float | int | str | bool]:
        """Features stored at build time (``docs/05`` §1.3)."""
        return dict(sorted(unit.features.items()))

    # --- materialization ---
    def materialize(
        self, spec: VariantSpec, out_dir: Path, ctx: MaterializeContext
    ) -> MaterializeResult:
        """Write the Harbor task (``docs/05`` §3-4)."""
        cfg = self._cfg(ctx.family_config)
        c = cfg.constraints
        constraints = VariantConstraints(
            min_units=c.min_units,
            max_units=c.max_units,
            max_hidden_fraction=c.max_hidden_fraction,
            require_visible=c.require_visible,
        )
        return materialize_bugfix(spec, out_dir, ctx, cfg, constraints)

    def gates(self) -> Sequence[Gate]:
        """Family gates (``docs/05`` §5)."""
        return [UnitNopGate(), PartialOracleGate(), BugfixLeakGate()]

    # --- outcomes ---
    def reward_modes(self) -> Sequence[RewardMode]:
        """Configured default mode first."""
        default = self.config.reward.default_mode
        return [default, *(m for m in ("binary", "fraction", "vector") if m != default)]

    def parse_results(self, verifier_output_dir: Path) -> VerifierOutput:
        """Read ``units.json``."""
        return VerifierOutput.model_validate_json(
            (verifier_output_dir / "units.json").read_text(encoding="utf-8")
        )

    # --- helpers ---
    def neighbors(self, spec: VariantSpec) -> Sequence[Neighbor]:
        """Knob moves and single-unit removals (unit additions need the pool: teacher's job)."""
        knobs = BugfixKnobs.model_validate(spec.knobs)
        moves: list[tuple[str, Knobs, tuple[str, ...]]] = []
        base = dict(spec.knobs)
        if knobs.hint_level < 3:
            moves.append(("hint_up", {**base, "hint_level": knobs.hint_level + 1}, spec.unit_ids))
        if knobs.hint_level > 0:
            moves.append(("hint_down", {**base, "hint_level": knobs.hint_level - 1}, spec.unit_ids))
        moves.append(
            ("toggle_stated_count", {**base, "stated_count": not knobs.stated_count}, spec.unit_ids)
        )
        if len(spec.unit_ids) - knobs.decoys > self.config.constraints.min_units:
            for uid in spec.unit_ids:
                rest = tuple(u for u in spec.unit_ids if u != uid)
                moves.append((f"drop_unit:{uid}", base, rest))
        return [
            Neighbor(
                move=move,
                spec=VariantSpec.create(
                    repo_id=spec.repo_id,
                    repo_asset_version=spec.repo_asset_version,
                    family=spec.family,
                    family_version=spec.family_version,
                    unit_ids=units,
                    knobs=knob_values,
                ),
            )
            for move, knob_values, units in moves
        ]

    def describe(self, spec: VariantSpec, knobs: Knobs | None = None) -> str:
        """One-line description for reports."""
        k = BugfixKnobs.model_validate(knobs if knobs is not None else spec.knobs)
        n = len(spec.unit_ids) - k.decoys
        return (
            f"bugfix on {spec.repo_id}: {n} regression{'s' if n != 1 else ''}"
            f", {k.decoys} decoy{'s' if k.decoys != 1 else ''}, hint_level={k.hint_level}"
            f", stated_count={str(k.stated_count).lower()}"
        )
