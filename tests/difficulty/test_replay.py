"""Replay harness and baselines (docs/06 §6, docs/13 E1/E2)."""

import numpy as np
import pytest

from envloom.difficulty.baselines import (
    BetaBaseline,
    EmpiricalRateBaseline,
    IrtPredictor,
    LogisticOnNBaseline,
    TaskPredictor,
)
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.replay import AdvanceEvent, ObserveEvent, ReplayEvent, n_bucket, run_replay
from envloom.schemas.rollout import RolloutResult
from tests.difficulty._truth import make_spec, make_world, random_specs, simulate, spec_map
from tests.difficulty.conftest import THETAS, VERSIONS, config


def _events(seed: int) -> tuple[list[ReplayEvent], int]:
    """Three versions; the last version's batches on *new* variants form the test set."""
    world = make_world(seed)
    world.theta = dict(zip(VERSIONS, THETAS, strict=True))
    rng = np.random.default_rng(seed)
    events: list[ReplayEvent] = []
    split = 0
    for v in VERSIONS:
        events.append(AdvanceEvent(v, 1000))
        n = 150 if v != "v2" else 60
        specs = random_specs(world, n, rng)
        res = simulate(world, specs, v, 4, rng, infra_error_rate=0.02)
        smap = spec_map(specs)
        for k in range(0, len(res), 40):
            events.append(ObserveEvent(res[k : k + 40], smap))
    split = len(events)
    test_specs = random_specs(world, 150, rng)
    res = simulate(world, test_specs, "v2", 8, rng)
    events.append(ObserveEvent(res, spec_map(test_specs)))
    return events, split


def _predictors(seed: int) -> list[TaskPredictor]:
    info = make_world(seed).info
    return [
        IrtPredictor(IrtModel(config(), info, seed=0)),
        EmpiricalRateBaseline(info),
        BetaBaseline(0.9, info),
        LogisticOnNBaseline(info),
    ]


def test_irt_beats_baselines_on_unbuilt_variants() -> None:
    events, split = _events(21)
    report = run_replay(events, _predictors(21), split)
    assert report.n_test_rollouts == 1200
    assert 0 < report.n_train_rollouts < 1600  # infra errors excluded
    irt = report.predictors["irt"]
    for name in ("empirical", "beta", "logistic_n"):
        base = report.predictors[name]
        assert irt.task.log_loss < base.task.log_loss, name
        assert irt.task.brier < base.task.brier, name
    assert irt.task.ece < 0.06
    assert irt.unit is not None and report.predictors["empirical"].unit is not None
    assert irt.unit.log_loss < report.predictors["empirical"].unit.log_loss
    assert report.predictors["beta"].unit is None  # no unit predictions
    assert set(irt.by_group) >= {"family:bugfix", "n:1", "n:2-3", "n:4-7"}
    assert irt.zero_variance["n_groups"] == 150
    assert irt.zero_variance["accuracy"] >= report.predictors["beta"].zero_variance["accuracy"]
    assert irt.reliability


def test_prequential_mode_learns_from_test_batches() -> None:
    world = make_world(22, n_repos=1, units_per_repo=10)
    world.theta = {"v0": 0.0}
    spec = make_spec(world, sorted(world.units)[0], world.all_units()[:2])
    rng = np.random.default_rng(0)
    batches: list[list[RolloutResult]] = [simulate(world, [spec], "v0", 8, rng) for _ in range(4)]
    events: list[ReplayEvent] = [AdvanceEvent("v0", 0)]
    events += [ObserveEvent(b, spec_map([spec])) for b in batches]
    static = run_replay(events, [EmpiricalRateBaseline()], split=1)
    online = run_replay(events, [EmpiricalRateBaseline()], split=1, prequential=True)
    assert static.predictors["empirical"].task.mean_predicted == pytest.approx(0.5)
    assert online.predictors["empirical"].task.mean_predicted != pytest.approx(0.5)


def test_replay_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        run_replay([], [EmpiricalRateBaseline(), EmpiricalRateBaseline()], 0)


def test_n_bucket() -> None:
    assert [n_bucket(n) for n in (1, 2, 3, 4, 7, 8, 20)] == [
        "1",
        "2-3",
        "2-3",
        "4-7",
        "4-7",
        "8+",
        "8+",
    ]


def test_logistic_on_n_learns_slope() -> None:
    world = make_world(23)
    world.theta = {"v0": 1.0}
    rng = np.random.default_rng(1)
    specs = random_specs(world, 300, rng, max_units=6)
    base = LogisticOnNBaseline()
    base.observe(simulate(world, specs, "v0", 4, rng), spec_map(specs))
    small = make_spec(world, sorted(world.units)[0], world.all_units()[:1])
    large = make_spec(world, sorted(world.units)[0], world.all_units()[:6])
    assert base.predict_pass(small, "v0") > base.predict_pass(large, "v0")
