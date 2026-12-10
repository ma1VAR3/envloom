"""E1: the difficulty model against simulated students (``docs/13`` §E1).

Two scenario runners measure what ``docs/13`` §E1 asks of the difficulty model, against the ground
truth of :mod:`envloom.sim` and through :func:`envloom.difficulty.replay.run_replay`:

* :func:`run_static` — a student with a scheduled ability per version (default: fixed per
  version). Training data are random variant specs of all but one repository, several versions.
  It reports **recovery** (correlation of estimated and true ``b_u``, error of ability
  differences between versions), **calibration on unbuilt variants** (new unit sets and knobs of
  the training repositories, time split) and on a **held-out repository** before and after a few
  observations from it, each against the baselines of ``docs/06`` §6 and against the true pass
  probabilities.
* :func:`run_learning` — a :class:`~envloom.sim.student.TrainingCurve` student trained on
  uniformly sampled specs, one policy version per ``steps_per_version`` trainer steps; every
  batch is predicted before it is observed (prequential), so the score measures how well the
  model tracks a moving ability.

Both are deterministic functions of their scenario (``docs/09``). The full sweeps behind
``docs/spikes/E1-simulated-students.md`` are run with ``scripts/e1_simulated_students.py``.
"""

import math
import time
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import Field

from envloom.config.models import DifficultyConfig
from envloom.difficulty.baselines import (
    BetaBaseline,
    EmpiricalRateBaseline,
    IrtPredictor,
    LogisticOnNBaseline,
    TaskPredictor,
)
from envloom.difficulty.info import StaticUnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.metrics import CalibrationSummary, log_loss
from envloom.difficulty.replay import (
    AdvanceEvent,
    ObserveEvent,
    ReplayEvent,
    ReplayReport,
    run_replay,
)
from envloom.schemas._base import Record, RewardMode
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng
from envloom.sim.family import MAX_UNITS, SyntheticFamily, stub_task_id
from envloom.sim.student import (
    LearningCurve,
    ScheduledCurve,
    SimulatedStudent,
    StudentConfig,
    TrainingCurve,
)
from envloom.sim.world import SYNTHETIC_FAMILY, SimWorld, WorldConfig
from envloom.workspace.difficulty import family_meta

__all__ = [
    "LearningResult",
    "LearningScenario",
    "Recovery",
    "StaticResult",
    "StaticScenario",
    "TruthGap",
    "random_specs",
    "run_learning",
    "run_static",
    "world_unit_info",
]

#: Names of the predictors every scenario compares.
PREDICTORS = ("irt", "empirical", "beta", "logistic_n")


# --------------------------------------------------------------------------- helpers
def world_unit_info(world: SimWorld, reward_mode: RewardMode = "binary") -> StaticUnitInfo:
    """A :class:`~envloom.difficulty.UnitInfo` for a world without a workspace.

    Features come from :meth:`SyntheticFamily.unit_features` and family metadata from
    :func:`envloom.workspace.difficulty.family_meta`, exactly as a synthetic workspace provides
    them.
    """
    family = SyntheticFamily()
    features = {u.unit_id: dict(family.unit_features(u)) for u in world.units}
    return StaticUnitInfo(features, {SYNTHETIC_FAMILY: family_meta(family, reward_mode)})


def random_specs(
    world: SimWorld,
    repo_ids: Sequence[str],
    n: int,
    rng: np.random.Generator,
    *,
    max_units: int = MAX_UNITS,
    vary_knobs: bool = True,
    exclude: frozenset[str] = frozenset(),
) -> list[VariantSpec]:
    """``n`` distinct random synthetic variant specs (uniform repo, unit count and knobs).

    Units of one spec never share an exclusivity key; specs whose variant ID is in ``exclude``
    (e.g. the training set) are redrawn.
    """
    pools = {r: world.units_of(r) for r in sorted(repo_ids)}
    repos = sorted(pools)
    seen = set(exclude)
    out: list[VariantSpec] = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        repo = repos[int(rng.integers(len(repos)))]
        pool = pools[repo]
        k = int(rng.integers(1, max_units + 1))
        chosen = []
        keys: set[str] = set()
        for i in rng.permutation(len(pool)).tolist():
            unit = pool[i]
            if keys.intersection(unit.exclusivity_keys):
                continue
            chosen.append(unit)
            keys.update(unit.exclusivity_keys)
            if len(chosen) == k:
                break
        knobs: dict[str, int | bool] = {}
        if vary_knobs:
            knobs = {
                "hint_level": int(rng.integers(0, 3)),
                "stated_count": bool(rng.integers(0, 2)),
                "decoys": int(rng.integers(0, 4)),
            }
        spec = VariantSpec.create(
            repo_id=repo,
            repo_asset_version=chosen[0].repo_asset_version,
            family=SYNTHETIC_FAMILY,
            family_version=SyntheticFamily.version,
            unit_ids=sorted(u.unit_id for u in chosen),
            knobs=knobs,
        )
        if spec.variant_id in seen:
            continue
        seen.add(spec.variant_id)
        out.append(spec)
    return out


def _observe_events(
    results: Sequence[RolloutResult], specs: Sequence[VariantSpec], chunk_groups: int, group: int
) -> list[ReplayEvent]:
    smap = {stub_task_id(s): s for s in specs}
    step = max(1, chunk_groups * group)
    return [ObserveEvent(list(results[i : i + step]), smap) for i in range(0, len(results), step)]


def _predictors(model: IrtModel, info: StaticUnitInfo, discount: float) -> list[TaskPredictor]:
    return [
        IrtPredictor(model),
        EmpiricalRateBaseline(info),
        BetaBaseline(discount, info),
        LogisticOnNBaseline(info),
    ]


class TruthGap(Record):
    """IRT predictions compared with the true pass probabilities of the same specs."""

    n_specs: int
    mae: float
    """Mean ``|p_predicted - p_true|`` over (spec, version) pairs."""
    max_abs: float
    oracle_log_loss: float
    """Log loss of the true probabilities on the observed outcomes (the floor)."""
    model_log_loss: float


def _truth_gap(
    pairs: Sequence[tuple[float, float]], outcomes: Sequence[tuple[float, float]]
) -> TruthGap:
    """``pairs``: (predicted, true) per spec; ``outcomes``: (predicted, true, y) expanded."""
    pred = np.array([p for p, _ in pairs])
    true = np.array([t for _, t in pairs])
    return TruthGap(
        n_specs=len(pairs),
        mae=float(np.mean(np.abs(pred - true))) if len(pairs) else float("nan"),
        max_abs=float(np.max(np.abs(pred - true))) if len(pairs) else float("nan"),
        oracle_log_loss=log_loss([t for t, _ in outcomes], [y for _, y in outcomes]),
        model_log_loss=float("nan"),
    )


def _gap(
    model: IrtModel,
    student: SimulatedStudent,
    results: Sequence[RolloutResult],
    specs: Mapping[str, VariantSpec],
) -> TruthGap:
    cache: dict[tuple[str, str], tuple[float, float]] = {}
    rows: list[tuple[float, float, float]] = []
    for res in results:
        if not res.usable_for_learning or res.reward is None:
            continue
        spec = specs[res.task_id]
        key = (spec.variant_id, res.policy_version)
        if key not in cache:
            cache[key] = (
                model.predict(spec, res.policy_version).p_mean,
                student.pass_probability(spec, res.policy_version),
            )
        p, t = cache[key]
        rows.append((p, t, float(res.reward)))
    gap = _truth_gap(list(cache.values()), [(t, y) for _, t, y in rows])
    return gap.model_copy(
        update={"model_log_loss": log_loss([p for p, _, _ in rows], [y for _, _, y in rows])}
    )


def _task_scores(report: ReplayReport) -> dict[str, CalibrationSummary]:
    return {name: rep.task for name, rep in sorted(report.predictors.items())}


# --------------------------------------------------------------------------- static scenario
class StaticScenario(Record):
    """Scheduled-ability student; train, then predict unbuilt variants and a held-out repo."""

    seed: int = Field(default=0, ge=0)
    world: WorldConfig = Field(default_factory=lambda: WorldConfig(n_repos=6, units_per_repo=40))
    """The world (its ``seed`` is replaced by :attr:`seed`)."""
    thetas: list[float] = Field(default_factory=lambda: [-1.0, -0.4, 0.2, 0.8])
    """True ability per version (:class:`ScheduledCurve`)."""
    steps_per_version: int = Field(default=100, ge=0)
    walk_sd: float = Field(default=0.0, ge=0.0)
    repo_sd: float = Field(default=0.0, ge=0.0)
    skill_sd: float = Field(default=0.0, ge=0.0)
    train_specs_per_version: int = Field(default=150, ge=1)
    test_specs_per_version: int = Field(default=60, ge=1)
    holdout_test_specs: int = Field(default=150, ge=1)
    holdout_observations: int = Field(default=16, ge=0)
    """Rollouts from the held-out repository learned before it is scored again (E2: <= 16)."""
    holdout_group_size: int = Field(default=4, ge=1)
    """Rollouts per task among those observations (1: 16 different tasks)."""
    group_size: int = Field(default=4, ge=1)
    test_group_size: int = Field(default=8, ge=1)
    max_units: int = Field(default=MAX_UNITS, ge=1, le=MAX_UNITS)
    difficulty: DifficultyConfig = Field(default_factory=DifficultyConfig)
    model_seed: int = 0


class Recovery(Record):
    """Parameter recovery of the IRT model."""

    n_units: int
    b_corr: float
    """Pearson correlation of estimated and true ``b_u`` over observed units."""
    b_slope: float
    """Slope of the regression of estimated on true ``b_u`` (1 = no shrinkage)."""
    theta_diff_rmse: float
    """RMSE of ``theta_v - theta_0`` (estimated vs true, mean ability over repos)."""
    theta_abs_rmse: float
    """RMSE of ``theta_v`` after removing the mean offset of ``theta - b`` location."""
    theta_true: list[float]
    theta_est: list[float]


class StaticResult(Record):
    """Output of :func:`run_static`."""

    scenario: StaticScenario
    recovery: Recovery
    unbuilt: dict[str, CalibrationSummary]
    unbuilt_unit: CalibrationSummary | None
    unbuilt_truth: TruthGap
    zero_variance: dict[str, dict[str, float]]
    holdout_cold: dict[str, CalibrationSummary]
    holdout_cold_truth: TruthGap
    holdout_warm: dict[str, CalibrationSummary]
    holdout_warm_truth: TruthGap
    seconds: float


def _recovery(
    model: IrtModel, world: SimWorld, student: SimulatedStudent, versions: Sequence[str]
) -> Recovery:
    est, true = [], []
    for unit in world.units:
        got = model.unit_difficulty(unit.unit_id)
        if got is not None:
            est.append(got[0])
            true.append(world.true_b(unit.unit_id))
    e, t = np.array(est), np.array(true)
    corr = float(np.corrcoef(e, t)[0, 1]) if len(e) > 2 else float("nan")
    slope = float(np.polyfit(t, e, 1)[0]) if len(e) > 2 else float("nan")
    th_est = np.array([model.ability(v)[0] for v in versions])
    th_true = np.array([student.true_theta(v) for v in versions])
    diff = (th_est - th_est[0]) - (th_true - th_true[0])
    # The location of theta and b is identified only through the priors; compare after aligning
    # by the mean b offset, which is what predictions depend on (theta - b).
    offset = float(np.mean(e - t)) if len(e) else 0.0
    return Recovery(
        n_units=len(e),
        b_corr=corr,
        b_slope=slope,
        theta_diff_rmse=float(np.sqrt(np.mean(diff[1:] ** 2))) if len(diff) > 1 else 0.0,
        theta_abs_rmse=float(np.sqrt(np.mean((th_est - offset - th_true) ** 2))),
        theta_true=[float(x) for x in th_true],
        theta_est=[float(x) for x in th_est],
    )


def run_static(scenario: StaticScenario | None = None) -> StaticResult:
    """Run the static E1 scenario (see the module docstring)."""
    sc = scenario or StaticScenario()
    started = time.perf_counter()
    world = SimWorld.generate(sc.world.model_copy(update={"seed": sc.seed}))
    student = SimulatedStudent(
        world,
        StudentConfig(
            seed=sc.seed,
            curve=ScheduledCurve(thetas=list(sc.thetas)),
            walk_sd=sc.walk_sd,
            repo_sd=sc.repo_sd,
            skill_sd=sc.skill_sd,
        ),
    )
    info = world_unit_info(world)
    rng = make_rng(sc.seed, "e1", "static", "specs")
    holdout = world.repo_ids[-1]
    train_repos = list(world.repo_ids[:-1])
    events: list[ReplayEvent] = []
    versions: list[str] = []
    train_ids: set[str] = set()
    for i in range(len(sc.thetas)):
        version = student.policy_version if i == 0 else student.advance()
        versions.append(version)
        events.append(AdvanceEvent(version, 0 if i == 0 else sc.steps_per_version))
        specs = random_specs(
            world, train_repos, sc.train_specs_per_version, rng, max_units=sc.max_units
        )
        train_ids.update(s.variant_id for s in specs)
        results = student.run(specs, sc.group_size)
        events += _observe_events(results, specs, 64, sc.group_size)
    split = len(events)
    test_events: list[ReplayEvent] = []
    test_results: list[RolloutResult] = []
    test_specs: dict[str, VariantSpec] = {}
    for version in versions:
        specs = random_specs(
            world,
            train_repos,
            sc.test_specs_per_version,
            rng,
            max_units=sc.max_units,
            exclude=frozenset(train_ids),
        )
        results = student.run(specs, sc.test_group_size, policy_version=version)
        test_events += _observe_events(results, specs, 10**6, sc.test_group_size)
        test_results += results
        test_specs.update({stub_task_id(s): s for s in specs})
    last = versions[-1]
    ho_specs = random_specs(world, [holdout], sc.holdout_test_specs, rng, max_units=sc.max_units)
    ho_results = student.run(ho_specs, sc.test_group_size, policy_version=last)
    ho_events = _observe_events(ho_results, ho_specs, 10**6, sc.test_group_size)
    n_warm_specs = max(1, math.ceil(sc.holdout_observations / sc.holdout_group_size))
    warm_specs = random_specs(
        world,
        [holdout],
        n_warm_specs,
        rng,
        max_units=sc.max_units,
        exclude=frozenset(s.variant_id for s in ho_specs),
    )
    warm_results = student.run(warm_specs, sc.holdout_group_size, policy_version=last)
    warm_results = warm_results[: sc.holdout_observations]

    model = IrtModel(sc.difficulty, info, seed=sc.model_seed)
    preds = _predictors(model, info, sc.difficulty.beta_fallback.discount)
    unbuilt = run_replay([*events, *test_events], preds, split, unit_info=info)
    recovery = _recovery(model, world, student, versions)
    unbuilt_truth = _gap(model, student, test_results, test_specs)
    ho_map = {stub_task_id(s): s for s in ho_specs}
    cold = run_replay(ho_events, preds, 0, unit_info=info)
    cold_truth = _gap(model, student, ho_results, ho_map)
    warm_events: list[ReplayEvent] = []
    if warm_results:
        warm_events = _observe_events(warm_results, warm_specs, 10**6, sc.holdout_group_size)
    warm = run_replay([*warm_events, *ho_events], preds, len(warm_events), unit_info=info)
    warm_truth = _gap(model, student, ho_results, ho_map)
    irt = unbuilt.predictors["irt"]
    return StaticResult(
        scenario=sc,
        recovery=recovery,
        unbuilt=_task_scores(unbuilt),
        unbuilt_unit=irt.unit,
        unbuilt_truth=unbuilt_truth,
        zero_variance={n: dict(r.zero_variance) for n, r in sorted(unbuilt.predictors.items())},
        holdout_cold=_task_scores(cold),
        holdout_cold_truth=cold_truth,
        holdout_warm=_task_scores(warm),
        holdout_warm_truth=warm_truth,
        seconds=time.perf_counter() - started,
    )


# --------------------------------------------------------------------------- learning scenario
class LearningScenario(Record):
    """A learning student trained on uniformly sampled specs; prequential evaluation."""

    seed: int = Field(default=0, ge=0)
    world: WorldConfig = Field(default_factory=lambda: WorldConfig(n_repos=6, units_per_repo=40))
    curve: LearningCurve = Field(
        default_factory=lambda: TrainingCurve(theta0=-1.0, gain=2.0, scale=150.0, transfer=0.7)
    )
    versions: int = Field(default=30, ge=2)
    steps_per_version: int = Field(default=10, ge=0)
    """Trainer steps between versions, passed to ``advance`` (scales the random-walk prior)."""
    groups_per_version: int = Field(default=24, ge=1)
    group_size: int = Field(default=8, ge=1)
    max_units: int = Field(default=MAX_UNITS, ge=1, le=MAX_UNITS)
    walk_sd: float = Field(default=0.0, ge=0.0)
    difficulty: DifficultyConfig = Field(default_factory=DifficultyConfig)
    model_seed: int = 0


class LearningResult(Record):
    """Output of :func:`run_learning`."""

    scenario: LearningScenario
    prequential: dict[str, CalibrationSummary]
    """Task-level scores of predictions made before each batch was observed."""
    zero_variance: dict[str, dict[str, float]]
    truth: TruthGap
    theta_true: list[float]
    theta_filtered: list[float]
    """Estimated ability of each version right after its own batch was observed."""
    theta_final: list[float]
    """Estimated ability of each version at the end (smoothed by later data)."""
    filtered_gain_rmse: float
    """RMSE of ``theta_v - theta_0`` (filtered estimate vs truth)."""
    final_gain_rmse: float
    drift_per_1k_steps: float
    """True ability change per 1000 trainer steps over the run."""
    mixed_group_share: float
    seconds: float


class _TrackingIrt(IrtPredictor):
    """:class:`IrtPredictor` that records predictions and filtered abilities."""

    def __init__(self, model: IrtModel) -> None:
        super().__init__(model)
        self.filtered: dict[str, float] = {}
        self.predicted: dict[tuple[str, str], float] = {}

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        super().observe(results, specs)
        version = self.model.current_version
        if version is not None:
            self.filtered[version] = self.model.ability(version)[0]

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        p = super().predict_pass(spec, policy_version)
        self.predicted[(spec.variant_id, policy_version)] = p
        return p


def run_learning(scenario: LearningScenario | None = None) -> LearningResult:
    """Run the learning-student E1 scenario (see the module docstring)."""
    sc = scenario or LearningScenario()
    started = time.perf_counter()
    world = SimWorld.generate(sc.world.model_copy(update={"seed": sc.seed}))
    student = SimulatedStudent(
        world, StudentConfig(seed=sc.seed, curve=sc.curve, walk_sd=sc.walk_sd)
    )
    info = world_unit_info(world)
    rng = make_rng(sc.seed, "e1", "learning", "specs")
    events: list[ReplayEvent] = []
    versions: list[str] = []
    all_specs: dict[str, VariantSpec] = {}
    rows: list[tuple[str, str, float]] = []
    mixed = groups = 0
    for i in range(sc.versions):
        version = student.policy_version if i == 0 else student.advance()
        versions.append(version)
        events.append(AdvanceEvent(version, 0 if i == 0 else sc.steps_per_version))
        specs = random_specs(
            world, world.repo_ids, sc.groups_per_version, rng, max_units=sc.max_units
        )
        results = student.run(specs, sc.group_size)
        student.train(results)
        events += _observe_events(results, specs, 10**6, sc.group_size)
        all_specs.update({stub_task_id(s): s for s in specs})
        for k in range(0, len(results), sc.group_size):
            rewards = {r.reward for r in results[k : k + sc.group_size]}
            mixed += len(rewards) > 1
            groups += 1
        rows += [
            (all_specs[r.task_id].variant_id, version, float(r.reward or 0.0)) for r in results
        ]
    model = IrtModel(sc.difficulty, info, seed=sc.model_seed)
    tracker = _TrackingIrt(model)
    baselines: list[TaskPredictor] = [
        tracker,
        EmpiricalRateBaseline(info),
        BetaBaseline(sc.difficulty.beta_fallback.discount, info),
        LogisticOnNBaseline(info),
    ]
    report = run_replay(events, baselines, 0, prequential=True, unit_info=info)
    by_id = {s.variant_id: s for s in all_specs.values()}
    truth_cache: dict[tuple[str, str], float] = {}
    for key in tracker.predicted:
        truth_cache[key] = student.pass_probability(by_id[key[0]], key[1])
    pairs = [(tracker.predicted[k], truth_cache[k]) for k in sorted(tracker.predicted)]
    gap = _truth_gap(pairs, [(truth_cache[(vid, v)], y) for vid, v, y in rows])
    gap = gap.model_copy(
        update={
            "model_log_loss": log_loss(
                [tracker.predicted[(vid, v)] for vid, v, _ in rows], [y for _, _, y in rows]
            )
        }
    )
    th_true = np.array([student.true_theta(v) for v in versions])
    th_filt = np.array([tracker.filtered.get(v, float("nan")) for v in versions])
    th_final = np.array([model.ability(v)[0] for v in versions])

    def gain_rmse(est: np.ndarray) -> float:
        diff = (est - est[0]) - (th_true - th_true[0])
        return float(np.sqrt(np.nanmean(diff[1:] ** 2)))

    total_steps = sc.steps_per_version * (sc.versions - 1)
    drift = (th_true[-1] - th_true[0]) / (total_steps / 1000.0) if total_steps else 0.0
    return LearningResult(
        scenario=sc,
        prequential=_task_scores(report),
        zero_variance={n: dict(r.zero_variance) for n, r in sorted(report.predictors.items())},
        truth=gap,
        theta_true=[float(x) for x in th_true],
        theta_filtered=[float(x) for x in th_filt],
        theta_final=[float(x) for x in th_final],
        filtered_gain_rmse=gain_rmse(th_filt),
        final_gain_rmse=gain_rmse(th_final),
        drift_per_1k_steps=float(drift),
        mixed_group_share=mixed / groups if groups else 0.0,
        seconds=time.perf_counter() - started,
    )
