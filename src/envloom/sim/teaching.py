"""Teachers on simulated students without a workspace (``docs/07``, ``docs/13`` §E1).

* :class:`SimTeacherContext` — an in-memory :class:`~envloom.teacher.TeacherContext` over a
  :class:`~envloom.sim.SimWorld`: the ``synthetic`` family, every repository accepted, chosen
  repositories marked holdout, and an archive of "materialized" tasks (stub task IDs, no files).
* :class:`UniformTeacher` and :class:`BandStubTeacher` — baselines implementing
  :class:`~envloom.teacher.Teacher`: uniform random specs, and the Phase 2 stub (Thompson draw,
  keep candidates inside the band, :func:`envloom.sim.curriculum.band_select`).
* :func:`run_teacher_loop` — any teacher against a :class:`~envloom.sim.SimulatedStudent` and an
  :class:`~envloom.difficulty.IrtModel`, with eval-only holdout probes (reported to the teacher
  only, never to the model), summarized by :class:`TeacherLoopStats`.
"""

import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import Field, JsonValue

from envloom.config.models import DifficultyConfig, TeacherConfig
from envloom.difficulty.base import DifficultyModel
from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.families.base import Family
from envloom.schemas._base import Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng
from envloom.sim.curriculum import band_select
from envloom.sim.family import MAX_UNITS, SyntheticFamily, stub_task_id
from envloom.sim.student import SimulatedStudent
from envloom.sim.world import SYNTHETIC_FAMILY, SimWorld, SyntheticKnobs
from envloom.teacher.base import (
    Candidate,
    Proposal,
    ProposalRequest,
    Teacher,
    TeacherContext,
    TeacherHooks,
)

__all__ = [
    "BandStubTeacher",
    "SimTeacherContext",
    "TeacherLoopConfig",
    "TeacherLoopStats",
    "UniformTeacher",
    "run_teacher_loop",
    "sim_difficulty_model",
]


def sim_difficulty_model(
    world: SimWorld,
    *,
    seed: int = 0,
    config: DifficultyConfig | None = None,
    families: Sequence[str] = (SYNTHETIC_FAMILY,),
) -> IrtModel:
    """An :class:`IrtModel` over a world without a workspace (features, synthetic knob directions).

    ``families`` names every family the world's units are offered under (all share the synthetic
    family's metadata).
    """
    meta = FamilyMeta(knob_directions=dict(SyntheticFamily().knob_directions()))
    info = StaticUnitInfo(
        {u.unit_id: dict(u.features) for u in world.units}, dict.fromkeys(families, meta)
    )
    return IrtModel(config, info, seed=seed)


class SimTeacherContext:
    """In-memory teacher context over a synthetic world (see the module docstring).

    Args:
        world: The synthetic world.
        holdout_repos: Repositories marked holdout (never proposed for training).
        repos: Repositories in the session (default: all of the world's).
        families: Family plugins by name (default: the synthetic family). Every family is
            offered the same units, which lets tests exercise family mixes on one world.
        family_mix: Target family shares (default: equal over ``families``).
    """

    def __init__(
        self,
        world: SimWorld,
        *,
        holdout_repos: Sequence[str] = (),
        repos: Sequence[str] | None = None,
        families: Mapping[str, Family] | None = None,
        family_mix: Mapping[str, float] | None = None,
    ) -> None:
        self.world = world
        self._families: dict[str, Family] = dict(
            sorted((families or {SYNTHETIC_FAMILY: SyntheticFamily()}).items())
        )
        mix = dict(family_mix or dict.fromkeys(self._families, 1.0))
        total = sum(mix.values())
        self._mix = {f: mix[f] / total for f in sorted(mix)}
        chosen = list(world.repo_ids if repos is None else repos)
        self._holdout = sorted(set(holdout_repos))
        self._training = sorted(r for r in chosen if r not in set(self._holdout))
        self._units = {r: world.units_of(r) for r in chosen}
        self._archive: dict[str, Candidate] = {}
        self._ready: dict[str, Candidate] = {}
        self._specs: dict[str, VariantSpec] = {}

    # --- TeacherContext ---
    def training_repos(self) -> Sequence[str]:
        """Repositories that are not holdout, sorted."""
        return list(self._training)

    def holdout_repos(self) -> Sequence[str]:
        """Holdout repositories, sorted."""
        return list(self._holdout)

    def families(self, repo_id: str) -> Sequence[str]:
        """All configured families."""
        return list(self._families)

    def family(self, name: str) -> Family:
        """A configured family plugin."""
        try:
            return self._families[name]
        except KeyError:
            raise KeyError(f"unknown family {name!r}") from None

    def family_mix(self) -> Mapping[str, float]:
        """The target family shares."""
        return dict(self._mix)

    def units(self, repo_id: str, family: str) -> Sequence[Unit]:
        """The world's units of the repository, sorted by ID."""
        if family not in self._families:
            return []
        return self._units.get(repo_id, [])

    def archive(self) -> Sequence[Candidate]:
        """Materialized tasks, sorted by task ID."""
        return [self._archive[k] for k in sorted(self._archive)]

    def ready(self) -> Sequence[Candidate]:
        """Prefetched tasks not yet proposed, sorted by task ID."""
        return [self._ready[k] for k in sorted(self._ready)]

    # --- simulation helpers ---
    def materialize(self, spec: VariantSpec) -> str:
        """Record ``spec`` as a materialized task (moving it out of the ready buffer)."""
        task_id = stub_task_id(spec)
        self._ready.pop(task_id, None)
        self._archive[task_id] = Candidate(spec=spec, kind="reuse", task_id=task_id)
        self._specs[task_id] = spec
        return task_id

    def prefetch(self, spec: VariantSpec) -> str:
        """Put ``spec`` into the ready buffer (unless it is already archived)."""
        task_id = stub_task_id(spec)
        if task_id not in self._archive:
            self._ready[task_id] = Candidate(spec=spec, kind="new_variant", task_id=task_id)
            self._specs[task_id] = spec
        return task_id

    def spec_of(self, task_id: str) -> VariantSpec:
        """Spec of a materialized or prefetched task."""
        return self._specs[task_id]


def random_spec(context: TeacherContext, repo_id: str, rng: np.random.Generator) -> VariantSpec:
    """A uniformly random valid synthetic spec (1..MAX_UNITS units, default knobs)."""
    units = context.units(repo_id, SYNTHETIC_FAMILY)
    k = int(rng.integers(1, MAX_UNITS + 1))
    chosen: list[Unit] = []
    keys: set[str] = set()
    for i in rng.permutation(len(units)).tolist():
        unit = units[i]
        if keys.intersection(unit.exclusivity_keys):
            continue
        chosen.append(unit)
        keys.update(unit.exclusivity_keys)
        if len(chosen) == k:
            break
    return VariantSpec.create(
        repo_id=repo_id,
        repo_asset_version=chosen[0].repo_asset_version,
        family=SYNTHETIC_FAMILY,
        family_version=context.family(SYNTHETIC_FAMILY).version,
        unit_ids=[u.unit_id for u in chosen],
        knobs=SyntheticKnobs().model_dump(mode="json"),
    )


class _BaselineTeacher(TeacherHooks):
    """Shared no-op lifecycle of the baseline teachers (usable in sessions on synthetic pools)."""

    name = "baseline"

    def __init__(self, context: TeacherContext, config: TeacherConfig | None = None) -> None:
        self.context = context
        self.config = config or TeacherConfig()

    def _random(self, k: int, rng: np.random.Generator) -> list[VariantSpec]:
        repos = list(self.context.training_repos())
        picks = rng.integers(0, len(repos), size=k).tolist()
        return [random_spec(self.context, repos[i], rng) for i in picks]

    def prefetch_targets(
        self, n: int, model: DifficultyModel, rng: np.random.Generator
    ) -> list[VariantSpec]:
        """None: baselines do not prefetch."""
        return []

    def observe(self, results: Sequence[RolloutResult], model: DifficultyModel) -> None:
        """Nothing to track."""

    def advance(self, policy_version: str, train_steps: int, model: DifficultyModel) -> None:
        """Nothing to track."""

    def update_settings(self, config: TeacherConfig) -> None:
        """Replace the settings."""
        self.config = config

    def state_dict(self) -> dict[str, JsonValue]:
        """Stateless."""
        return {}

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Stateless."""

    @staticmethod
    def _proposal(request: ProposalRequest, specs: Sequence[VariantSpec]) -> Proposal:
        return Proposal(
            request_id=request.request_id,
            selected=[Candidate(spec=s, kind="new_variant") for s in specs],
            scored=[],
            rng_path="baseline",
        )


class UniformTeacher(_BaselineTeacher):
    """Uniformly random specs over the training repositories."""

    name = "uniform"

    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """``n`` random specs."""
        return self._proposal(request, self._random(request.n, rng))


class BandStubTeacher(_BaselineTeacher):
    """The Phase 2 stub: one Thompson draw, keep random candidates inside ``teacher.band``."""

    name = "band_stub"

    def __init__(
        self,
        context: TeacherContext,
        config: TeacherConfig | None = None,
        *,
        candidates_per_slot: int = 8,
    ) -> None:
        super().__init__(context, config)
        self.candidates_per_slot = candidates_per_slot

    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """Band selection over ``candidates_per_slot * n`` random specs."""
        cands = self._random(self.candidates_per_slot * request.n, rng)
        draw = model.sample(rng)
        sampled = [draw.pass_probability(s, request.policy_version) for s in cands]
        band = (self.config.band[0], self.config.band[1])
        return self._proposal(request, band_select(cands, sampled, request.n, band))


class TeacherLoopConfig(Record):
    """Settings of :func:`run_teacher_loop`."""

    steps: int = Field(default=30, ge=1)
    groups_per_step: int = Field(default=16, ge=1)
    group_size: int = Field(default=8, ge=1)
    probe_group_size: int = Field(default=4, ge=1)
    steps_per_version: int = Field(default=10, ge=0)
    prefetch: int = Field(default=0, ge=0)
    """Specs to request from ``teacher.prefetch_targets`` and buffer before each proposal."""
    seed: int = Field(default=0, ge=0)


class TeacherLoopStats(Record):
    """Outcome of one :func:`run_teacher_loop` run."""

    teacher: str
    groups: int
    rollouts: int
    zero_variance_share: float
    all_fail_share: float
    all_pass_share: float
    mean_true_pass: float
    true_in_band_share: float
    theta_start: float
    theta_end: float
    """True ability averaged over all repositories (training and holdout)."""
    theta_gain: float
    train_theta_end: float
    holdout_theta_end: float | None
    holdout_gap: float | None
    """True ``theta_train - theta_holdout`` at the end (``None`` without holdout repos)."""
    repos_covered: int
    repo_coverage: float
    """Share of training repositories proposed at least once."""
    max_repo_share: float
    units_covered: int
    probe_rollouts: int
    exploration_multiplier_max: float
    mean_propose_ms: float
    seconds: float


def run_teacher_loop(
    teacher: Teacher,
    context: SimTeacherContext,
    student: SimulatedStudent,
    model: IrtModel,
    config: TeacherLoopConfig | None = None,
    *,
    name: str | None = None,
) -> TeacherLoopStats:
    """Run ``teacher`` for ``config.steps`` proposals at equal rollout budget and summarize.

    Each step: propose, materialize (stub IDs), roll out one group per task, observe (model, then
    teacher), run eval-only probes (teacher only), train the student, advance all three.
    """
    cfg = config or TeacherLoopConfig()
    started = time.perf_counter()
    band = teacher_band(teacher)
    model.advance(student.policy_version, 0, new_chain=True)
    teacher.advance(student.policy_version, 0, model)
    theta_start = student.true_theta()
    zero = fail = passed = in_band = groups = rollouts = probe_rollouts = 0
    true_p = 0.0
    propose_s = 0.0
    repo_counts: Counter[str] = Counter()
    units: set[str] = set()
    mult_max = 1.0
    for step in range(cfg.steps):
        version = student.policy_version
        if cfg.prefetch:
            prng = make_rng(cfg.seed, "sim", "teacher_loop", "prefetch", str(step))
            for spec in teacher.prefetch_targets(cfg.prefetch, model, prng):
                context.prefetch(spec)
        rng = make_rng(cfg.seed, "sim", "teacher_loop", str(step))
        request = ProposalRequest(
            request_id=f"r{step}", n=cfg.groups_per_step, policy_version=version
        )
        t0 = time.perf_counter()
        proposal = teacher.propose(request, model, rng)
        propose_s += time.perf_counter() - t0
        specs = [c.spec for c in proposal.selected]
        for spec in specs:
            context.materialize(spec)
            p = student.pass_probability(spec, version)
            true_p += p
            in_band += band[0] <= p <= band[1]
            repo_counts[spec.repo_id] += 1
            units.update(spec.unit_ids)
        results = student.run(specs, cfg.group_size)
        for i in range(0, len(results), cfg.group_size):
            rewards = {r.reward for r in results[i : i + cfg.group_size]}
            if len(rewards) == 1:
                zero += 1
                fail += rewards == {0.0}
                passed += rewards == {1.0}
            groups += 1
        rollouts += len(results)
        model.observe(results, {stub_task_id(s): s for s in specs})
        teacher.observe(results, model)
        if proposal.eval_probes:
            probe_specs = [c.spec for c in proposal.eval_probes]
            for spec in probe_specs:
                context.materialize(spec)
            probe = student.run(probe_specs, cfg.probe_group_size, is_eval_only=True)
            probe_rollouts += len(probe)
            teacher.observe(probe, model)  # never model.observe: holdout keeps its prior
        student.train(results)
        new_version = student.advance()
        model.advance(new_version, cfg.steps_per_version)
        teacher.advance(new_version, cfg.steps_per_version, model)
        mult_max = max(mult_max, float(getattr(teacher, "exploration_multiplier", 1.0)))
    training = list(context.training_repos())
    holdout = list(context.holdout_repos())
    train_theta = float(np.mean([student.true_theta(repo_id=r) for r in training]))
    hold_theta = (
        float(np.mean([student.true_theta(repo_id=r) for r in holdout])) if holdout else None
    )
    total = sum(repo_counts.values())
    theta_end = student.true_theta()
    return TeacherLoopStats(
        teacher=name or str(getattr(teacher, "name", type(teacher).__name__)),
        groups=groups,
        rollouts=rollouts,
        zero_variance_share=zero / groups if groups else math.nan,
        all_fail_share=fail / groups if groups else math.nan,
        all_pass_share=passed / groups if groups else math.nan,
        mean_true_pass=true_p / groups if groups else math.nan,
        true_in_band_share=in_band / groups if groups else math.nan,
        theta_start=theta_start,
        theta_end=theta_end,
        theta_gain=theta_end - theta_start,
        train_theta_end=train_theta,
        holdout_theta_end=hold_theta,
        holdout_gap=train_theta - hold_theta if hold_theta is not None else None,
        repos_covered=len(repo_counts),
        repo_coverage=len(repo_counts) / len(training) if training else 0.0,
        max_repo_share=max(repo_counts.values()) / total if total else 0.0,
        units_covered=len(units),
        probe_rollouts=probe_rollouts,
        exploration_multiplier_max=mult_max,
        mean_propose_ms=1000.0 * propose_s / cfg.steps,
        seconds=time.perf_counter() - started,
    )


def teacher_band(teacher: Teacher) -> tuple[float, float]:
    """The configured band of a teacher (default band if it has no ``config``)."""
    config = getattr(teacher, "config", None)
    band = config.band if isinstance(config, TeacherConfig) else TeacherConfig().band
    return band[0], band[1]
