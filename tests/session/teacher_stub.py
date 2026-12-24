"""A placeholder teacher implementing the Phase 3 :class:`~envloom.teacher.base.Teacher` contract.

It is *not* the real teacher (``docs/07``); it only exercises the session's side of the contract:
candidates from the archive, the ready buffer and random unit subsets of every training repo and
family, one Thompson draw per proposal, :func:`envloom.sim.curriculum.band_select`, an exposure
counter capped by ``caps.max_task_reuse``, held-out probes every ``probe_every`` proposals, and a
state that round-trips exactly.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import JsonValue

from envloom.config.models import TeacherConfig
from envloom.difficulty.base import DifficultyModel
from envloom.schemas.events import CandidateRecord, ExplorationAdjustedPayload
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.sim.curriculum import band_select
from envloom.teacher.base import Candidate, Proposal, ProposalRequest, TeacherContext, TeacherHooks


def _draw_units(units: Sequence[Unit], k: int, rng: np.random.Generator) -> list[Unit] | None:
    chosen: list[Unit] = []
    keys: set[str] = set()
    for i in rng.permutation(len(units)).tolist():
        unit = units[i]
        if keys.intersection(unit.exclusivity_keys):
            continue
        chosen.append(unit)
        keys.update(unit.exclusivity_keys)
        if len(chosen) == k:
            return chosen
    return None


class StubTeacher(TeacherHooks):
    """Band-selecting placeholder teacher (see the module docstring)."""

    def __init__(
        self,
        ctx: TeacherContext,
        config: TeacherConfig,
        *,
        unbuilt_per_pair: int = 6,
        max_units: int = 3,
        probe_every: int = 3,
    ) -> None:
        self.ctx = ctx
        self.config = config
        self.unbuilt_per_pair = unbuilt_per_pair
        self.max_units = max_units
        self.probe_every = probe_every
        self.exposure: dict[str, int] = {}
        self.observed = 0
        self.proposals = 0
        self.versions: list[str] = []
        self.substitutions: list[list[str]] = []

    # --- candidates ---
    def _unbuilt(
        self, repos: Sequence[str], per_pair: int, rng: np.random.Generator
    ) -> list[VariantSpec]:
        out: dict[str, VariantSpec] = {}
        for repo_id in repos:
            for family in self.ctx.families(repo_id):
                units = list(self.ctx.units(repo_id, family))
                if not units:
                    continue
                plugin = self.ctx.family(family)
                for _ in range(per_pair):
                    k = int(rng.integers(1, self.max_units + 1))
                    chosen = _draw_units(units, k, rng)
                    if chosen is None:
                        continue
                    spec = VariantSpec.create(
                        repo_id=repo_id,
                        repo_asset_version=chosen[0].repo_asset_version,
                        family=family,
                        family_version=plugin.version,
                        unit_ids=[u.unit_id for u in chosen],
                    )
                    out.setdefault(spec.variant_id, spec)
        return [out[v] for v in sorted(out)]

    def _candidates(self, rng: np.random.Generator) -> list[Candidate]:
        cands: dict[str, Candidate] = {}
        training = set(self.ctx.training_repos())
        for c in [*self.ctx.archive(), *self.ctx.ready()]:
            if c.spec.repo_id in training:  # the archive also holds held-out probe tasks
                cands[c.spec.variant_id] = c
        for spec in self._unbuilt(self.ctx.training_repos(), self.unbuilt_per_pair, rng):
            cands.setdefault(spec.variant_id, Candidate(spec=spec, kind="new_variant"))
        cap = self.config.caps.max_task_reuse
        return [c for v, c in sorted(cands.items()) if self.exposure.get(v, 0) < cap]

    # --- contract ---
    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """Thompson draw, band selection, exposure update."""
        cands = self._candidates(rng)
        draw = model.sample(rng)
        p = [draw.pass_probability(c.spec, request.policy_version) for c in cands]
        lo, hi = self.config.band
        chosen_specs = band_select([c.spec for c in cands], p, request.n, (lo, hi))
        chosen_ids = {s.variant_id for s in chosen_specs}
        selected = [c for c in cands if c.spec.variant_id in chosen_ids]
        g = self.config.group_size
        scored = [
            CandidateRecord(
                variant_id=c.spec.variant_id,
                kind=c.kind,
                task_id=c.task_id,
                p_sample=pi,
                p_mean=pi,
                learning_value=1 - pi**g - (1 - pi) ** g,
                novelty=1.0,
                info_bonus=0.0,
                cost=0.0,
                score=1 - pi**g - (1 - pi) ** g,
            )
            for c, pi in zip(cands, p, strict=True)
        ]
        for c in selected:
            self.exposure[c.spec.variant_id] = self.exposure.get(c.spec.variant_id, 0) + 1
        probes: list[Candidate] = []
        self.proposals += 1
        holdout = list(self.ctx.holdout_repos())
        if request.include_eval_probes and holdout and self.proposals % self.probe_every == 0:
            probes = [Candidate(spec=s, kind="new_repo") for s in self._unbuilt(holdout, 1, rng)]
        return Proposal(
            request_id=request.request_id,
            selected=selected,
            scored=scored,
            eval_probes=probes,
            rng_path="stub",
        )

    def prefetch_targets(
        self, n: int, model: DifficultyModel, rng: np.random.Generator
    ) -> list[VariantSpec]:
        """Random unbuilt specs; no state change."""
        per_pair = max(1, n)
        return self._unbuilt(self.ctx.training_repos(), per_pair, rng)[: max(n, 0) * 2]

    def observe(self, results: Sequence[RolloutResult], model: DifficultyModel) -> None:
        """Count usable results."""
        assert all(not r.infra_error for r in results)
        self.observed += len(results)

    def advance(self, policy_version: str, train_steps: int, model: DifficultyModel) -> None:
        """Record the version."""
        self.versions.append(policy_version)

    def substituted(self, selected: VariantSpec, delivered: VariantSpec) -> None:
        """Move the exposure to the delivered task and remember the pair."""
        self.exposure[selected.variant_id] = self.exposure.get(selected.variant_id, 1) - 1
        self.exposure[delivered.variant_id] = self.exposure.get(delivered.variant_id, 0) + 1
        self.substitutions.append([selected.variant_id, delivered.variant_id])

    def update_settings(self, config: TeacherConfig) -> None:
        """Take the new settings."""
        self.config = config

    def state_dict(self) -> dict[str, JsonValue]:
        """Exposure, counters, versions and settings."""
        return {
            "exposure": dict(sorted(self.exposure.items())),
            "observed": self.observed,
            "proposals": self.proposals,
            "versions": list(self.versions),
            "substitutions": [list[JsonValue](p) for p in self.substitutions],
            "config": self.config.model_dump(mode="json"),
        }

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Inverse of :meth:`state_dict`."""
        exposure = state["exposure"]
        assert isinstance(exposure, dict)
        self.exposure = {str(k): int(str(v)) for k, v in exposure.items()}
        self.observed = int(str(state["observed"]))
        self.proposals = int(str(state["proposals"]))
        versions = state["versions"]
        assert isinstance(versions, list)
        self.versions = [str(v) for v in versions]
        subs = state["substitutions"]
        assert isinstance(subs, list)
        self.substitutions = [[str(x) for x in p] for p in subs if isinstance(p, list)]
        self.config = TeacherConfig.model_validate(state["config"])


def stub_factory(ctx: TeacherContext, config: TeacherConfig, seed: int) -> StubTeacher:
    """Teacher factory for ``Workspace.session(teacher=...)``."""
    return StubTeacher(ctx, config)


class AdjustingTeacher(StubTeacher):
    """Stub teacher that overrides the ``drain_adjustments`` and ``diagnostics`` hooks."""

    def __init__(self, ctx: TeacherContext, config: TeacherConfig) -> None:
        super().__init__(ctx, config)
        self._pending: list[dict[str, JsonValue]] = []

    def observe(self, results: Sequence[RolloutResult], model: DifficultyModel) -> None:
        """Count results and queue one adjustment per call (as plain dicts, as a duck type may)."""
        super().observe(results, model)
        w = float(self.observed)
        self._pending.append(
            {"old_weights": {"novelty": w - 1}, "new_weights": {"novelty": w}, "reason": "test"}
        )

    def drain_adjustments(self) -> list[ExplorationAdjustedPayload]:
        """Return and clear the queued adjustments."""
        out, self._pending = self._pending, []
        return [ExplorationAdjustedPayload.model_validate(item) for item in out]

    def diagnostics(self) -> dict[str, JsonValue]:
        """Teacher-side diagnostics for the status JSON."""
        return {"observed": self.observed, "theta_gap": None}


def adjusting_factory(ctx: TeacherContext, config: TeacherConfig, seed: int) -> AdjustingTeacher:
    """Teacher factory for :class:`AdjustingTeacher`."""
    return AdjustingTeacher(ctx, config)
