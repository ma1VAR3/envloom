"""Holdout plan and overfitting detector (docs/07 §5, D-33)."""

import math

import numpy as np
import pytest

from envloom.config.models import HoldoutConfig
from envloom.sim import SimWorld, WorldConfig
from envloom.teacher import OverfitDetector, plan_holdout
from envloom.teacher.holdout import MAX_EXPLORE_STEPS, fit_offset, unit_module


def _units(world: SimWorld) -> dict[str, list]:  # type: ignore[type-arg]
    return {r: world.units_of(r) for r in world.repo_ids}


def test_repo_mode_with_enough_repos(world: SimWorld) -> None:
    ids = list(world.repo_ids)
    plan = plan_holdout(ids[:5], ids[5:], _units(world), seed=1, min_repos=5)
    assert plan.mode == "repo" and plan.holdout_repos == {ids[5]}
    assert not plan.held_out_units
    unit = world.units_of(ids[5])[0]
    assert not plan.is_training_unit(unit.unit_id, ids[5])
    assert plan.is_probe_unit(unit.unit_id, ids[5])


def test_module_mode_with_few_repos(world: SimWorld) -> None:
    ids = list(world.repo_ids)[:2]
    units = {r: world.units_of(r) for r in ids}
    plan = plan_holdout(ids, [], units, seed=1, min_repos=5)
    assert plan.mode == "module"
    for repo in ids:
        modules = {unit_module(u) for u in units[repo]}
        held = set(plan.held_out_modules[repo])
        assert held and held < modules  # some but not all modules
        for u in units[repo]:
            assert (u.unit_id in plan.held_out_units) == (unit_module(u) in held)
            assert plan.is_training_unit(u.unit_id, repo) != plan.is_probe_unit(u.unit_id, repo)
    # Deterministic, and independent of the other repo being present.
    again = plan_holdout(ids[:1], [], {ids[0]: units[ids[0]]}, seed=1, min_repos=5)
    assert again.held_out_modules[ids[0]] == plan.held_out_modules[ids[0]]
    other_seed = plan_holdout(ids, [], units, seed=2, min_repos=5)
    assert other_seed.mode == "module"


def test_unit_subset_when_a_repo_has_few_modules() -> None:
    world = SimWorld.generate(WorldConfig(seed=3, n_repos=1, units_per_repo=12))
    repo = world.repo_ids[0]
    units = world.units_of(repo)
    assert len({unit_module(u) for u in units}) < 3
    plan = plan_holdout([repo], [], {repo: units}, seed=0, min_repos=5)
    assert plan.mode == "module" and repo not in plan.held_out_modules
    assert 0 < len(plan.held_out_units) < len(units)


def test_fit_offset_recovers_a_shift() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 1.0, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(logits - 0.8)))).astype(float)
    assert fit_offset(list(zip(logits.tolist(), y.tolist(), strict=True))) == pytest.approx(
        -0.8, abs=0.1
    )


def _round(det: OverfitDetector, delta: float, rng: np.random.Generator) -> None:
    for logit in rng.normal(0.0, 1.0, 400).tolist():
        det.add(logit, float(rng.random() < 1 / (1 + math.exp(-(logit + delta)))))


def test_detector_widens_exploration_on_a_growing_gap_and_decays() -> None:
    cfg = HoldoutConfig(gap_tolerance_per_1k=0.15, explore_gain=0.25)
    det = OverfitDetector()
    rng = np.random.default_rng(1)
    assert det.estimate(0, cfg, 1.6) is None  # no probes yet
    adjustments = []
    for k in range(6):  # the gap grows by 0.4 logits every 500 steps
        _round(det, -0.4 * k, rng)
        adj = det.estimate(500 * k, cfg, 1.6)
        if adj is not None:
            adjustments.append(adj)
    assert adjustments, "a widening gap must raise exploration"
    assert det.multiplier == pytest.approx(1.25**MAX_EXPLORE_STEPS)
    assert adjustments[0].new_weights["new_repo"] == pytest.approx(1.6 * 1.25)
    assert adjustments[0].old_weights["unit_novelty_exponent"] == 1.0
    for k in range(6, 14):  # the gap closes again
        _round(det, -2.0 + 0.4 * (k - 5), rng)
        det.estimate(500 * k, cfg, 1.6)
    assert det.multiplier == 1.0


def test_detector_state_round_trip() -> None:
    det = OverfitDetector()
    rng = np.random.default_rng(2)
    _round(det, -0.5, rng)
    det.estimate(100, HoldoutConfig(), 1.6)
    det.add(0.3, 1.0)
    other = OverfitDetector()
    other.load_state_dict(det.state_dict())
    assert other.state_dict() == det.state_dict()
    with pytest.raises(ValueError):
        other.load_state_dict({"pending": 1, "history": [], "multiplier": 1.0})
