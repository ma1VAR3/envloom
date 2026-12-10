"""Larger recovery runs and a performance smoke test (``-m slow``; numbers printed with ``-s``)."""

import time

import numpy as np
import pytest

from envloom.config.models import DifficultyConfig
from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.metrics import expected_calibration_error, log_loss
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.variant import VariantSpec
from tests.difficulty._truth import (
    make_world,
    pass_outcome,
    random_specs,
    simulate,
    spec_map,
    task_id,
    true_pass_probability,
)
from tests.difficulty.conftest import config

pytestmark = pytest.mark.slow


def test_large_recovery_and_calibration() -> None:
    versions = [f"v{i}" for i in range(5)]
    world = make_world(31, n_repos=5, units_per_repo=200)
    world.theta = dict(zip(versions, np.linspace(-1.0, 1.0, 5).tolist(), strict=True))
    model = IrtModel(config(refit_every_unit_obs=20_000), world.info, seed=0)
    rng = np.random.default_rng(31)
    t0 = time.perf_counter()
    for v in versions:
        model.advance(v, 1000)
        specs = random_specs(world, 1000, rng, max_units=8)
        results = simulate(world, specs, v, 4, rng)
        smap = spec_map(specs)
        for k in range(0, len(results), 256):
            model.observe(results[k : k + 256], smap)
    model.refit()
    train_s = time.perf_counter() - t0
    units = world.all_units()
    b_hat = [model.unit_difficulty(u) for u in units if model.unit_difficulty(u) is not None]
    b_true = [world.b[u] for u in units if model.unit_difficulty(u) is not None]
    corr_b = float(np.corrcoef([b[0] for b in b_hat if b is not None], b_true)[0, 1])
    thetas = [model.ability(v)[0] for v in versions]
    corr_theta = float(np.corrcoef(thetas, [world.theta[v] for v in versions])[0, 1])
    gap_err = float(np.max(np.abs(np.diff(thetas) - 0.5)))
    test_specs = random_specs(world, 500, rng, max_units=8)
    p = [model.predict(s, "v4").p_mean for s in test_specs]
    truth = [true_pass_probability(world, s, "v4", n_mc=4000) for s in test_specs]
    res = simulate(world, test_specs, "v4", 8, rng)
    y = [pass_outcome(r) for r in res]
    ece = expected_calibration_error(np.repeat(p, 8), y)
    ll = log_loss(np.repeat(p, 8), y)
    corr_p = float(np.corrcoef(p, truth)[0, 1])
    print(
        f"\nlarge recovery: {model.n_unit_observations} unit obs, train {train_s:.1f}s; "
        f"corr(b)={corr_b:.3f} corr(theta)={corr_theta:.3f} max theta-gap error={gap_err:.3f}; "
        f"held-out: corr(p, p_true)={corr_p:.3f} ECE={ece:.3f} log loss={ll:.3f}"
    )
    assert corr_b > 0.9
    assert corr_theta > 0.98 and gap_err < 0.15
    assert corr_p > 0.95
    assert ece < 0.03


def _synthetic_store(model: IrtModel, n_units: int, n_obs: int, seed: int) -> list[VariantSpec]:
    """Fill the observation store directly (bypassing pydantic) at scale."""
    rng = np.random.default_rng(seed)
    n_repos, n_versions = 100, 10
    for v in range(n_versions):
        model.advance(f"v{v}", 1000)
    repo_of = rng.integers(0, n_repos, n_units)
    by_repo = [np.flatnonzero(repo_of == r) for r in range(n_repos)]
    sizes = rng.integers(3, 200, n_units)
    b_true = (
        0.5 * np.log1p(sizes)
        - 1.5
        + rng.normal(0, 0.7, n_repos)[repo_of]
        + rng.normal(0, 0.6, n_units)
    )
    ids = [f"u-{i:012x}" for i in range(n_units)]
    specs, tasks = [], []
    for _ in range(max(2 * n_units, n_obs // 40)):
        r = int(rng.integers(0, n_repos))
        chosen = rng.choice(by_repo[r], size=min(int(rng.integers(1, 9)), len(by_repo[r])))
        spec = VariantSpec.create(
            repo_id=f"r{r}",
            repo_asset_version="ra-0",
            family="bugfix",
            family_version="1",
            unit_ids=[ids[i] for i in chosen],
            knobs={"hint_level": int(rng.integers(0, 3))},
        )
        specs.append(spec)
        tasks.append((model._task(spec), np.unique(chosen)))
    theta = np.linspace(-0.5, 1.5, n_versions)
    rows: list[tuple[int, int, int, list[tuple[int, float]]]] = []
    count = 0
    while count < n_obs:
        t_idx, members = tasks[int(rng.integers(0, len(tasks)))]
        v = int(rng.integers(0, n_versions))
        z = theta[v] - b_true[members] - 0.3 * np.log(len(members)) + rng.normal()
        y = (rng.random(len(members)) < 1 / (1 + np.exp(-z))).astype(float)
        obs = sorted(zip([model._u_index[ids[i]] for i in members], y.tolist(), strict=True))
        rows.append((v, t_idx, int(rng.random() < 0.03), obs))
        count += len(members)
        if len(rows) >= 100_000:
            model._append(rows)
            rows = []
    if rows:
        model._append(rows)
    model._n_unit_obs = model._obs_since_refit = count
    return specs


@pytest.mark.parametrize(("n_units", "n_obs"), [(100_000, 1_000_000)])
def test_perf_smoke(n_units: int, n_obs: int) -> None:
    info = StaticUnitInfo(
        {f"u-{i:012x}": {"size": 3 + i % 197} for i in range(n_units)},
        {"bugfix": FamilyMeta(knob_directions={"hint_level": "harder_down"})},
    )
    model = IrtModel(DifficultyConfig(refit_every_unit_obs=10**12), info, auto_refit=False)
    t0 = time.perf_counter()
    specs = _synthetic_store(model, n_units, n_obs, seed=0)
    ingest_s = time.perf_counter() - t0
    cold = model.refit()
    warm = model.refit()
    # online update of one report batch (256 rollouts in groups of 8) on the big model
    batch = []
    for g in range(32):
        spec = specs[g]
        for j in range(8):
            batch.append(
                RolloutResult(
                    task_id=task_id(spec),
                    policy_version="v9",
                    rollout_id=f"p{g}-{j}",
                    units=[
                        RolloutUnit(unit_id=u, outcome="solved" if (j + k) % 2 else "unsolved")
                        for k, u in enumerate(spec.unit_ids)
                    ],
                )
            )
    t0 = time.perf_counter()
    model.observe(batch, spec_map(specs[:32]))
    observe_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for spec in specs[:200]:
        model.predict(spec)
    predict_ms = (time.perf_counter() - t0) / 200 * 1e3
    t0 = time.perf_counter()
    draw = model.sample(np.random.default_rng(0))
    for spec in specs[:200]:
        draw.pass_probability(spec, "v9")
    sample_ms = (time.perf_counter() - t0) / 200 * 1e3
    print(
        f"\nperf: {n_units} units, {model.n_unit_observations} unit obs "
        f"({cold.metrics['stored_rollouts']:.0f} stored rollouts), ingest {ingest_s:.1f}s; "
        f"cold refit {cold.duration_s:.1f}s ({cold.metrics['iterations']:.0f} it), "
        f"warm refit {warm.duration_s:.1f}s ({warm.metrics['iterations']:.0f} it); "
        f"observe(256 rollouts) {observe_s * 1e3:.0f}ms; predict {predict_ms:.2f}ms; "
        f"posterior-sample query {sample_ms:.2f}ms"
    )
    assert cold.metrics["nll_after_per_obs"] < cold.metrics["nll_before_per_obs"]
    assert warm.duration_s < 60
