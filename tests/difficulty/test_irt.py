"""IrtModel against simulated ground truth (docs/06, docs/13 E1)."""

import json
import math

import numpy as np
import pytest
from pydantic import JsonValue

from envloom.difficulty import DifficultyModel, IrtModel, PosteriorSample, Prediction
from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.difficulty.metrics import expected_calibration_error, log_loss
from envloom.errors import ConfigError, NotFoundError
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.variant import VariantSpec
from tests.difficulty._truth import (
    FAMILY,
    make_spec,
    make_world,
    pass_outcome,
    random_specs,
    simulate,
    spec_map,
    task_id,
    true_pass_probability,
)
from tests.difficulty.conftest import THETAS, VERSIONS, Fitted, config, train


def _corr(a: list[float], b: list[float]) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def test_implements_protocol() -> None:
    model = IrtModel()
    assert isinstance(model, DifficultyModel)
    assert isinstance(model.sample(np.random.default_rng(0)), PosteriorSample)


def test_recovers_unit_difficulty_and_ability(fitted: Fitted) -> None:
    world, model = fitted.world, fitted.model
    units = world.all_units()
    est = [model.unit_difficulty(u) for u in units]
    assert all(e is not None for e in est)
    b_hat = [e[0] for e in est if e is not None]
    assert _corr(b_hat, [world.b[u] for u in units]) > 0.85
    thetas = [model.ability(v)[0] for v in VERSIONS]
    assert thetas == sorted(thetas)
    # theta and b share an arbitrary offset; differences are identified.
    gaps = np.diff(thetas)
    assert np.allclose(gaps, np.diff(THETAS), atol=0.3)


def test_held_out_variants_are_calibrated(fitted: Fitted) -> None:
    world, model = fitted.world, fitted.model
    rng = np.random.default_rng(99)
    specs = random_specs(world, 300, rng)
    p = [model.predict(s, "v2").p_mean for s in specs]
    truth = [true_pass_probability(world, s, "v2") for s in specs]
    assert _corr(p, truth) > 0.9
    results = simulate(world, specs, "v2", 8, rng)
    y = [pass_outcome(r) for r in results]
    pp = np.repeat(p, 8)
    assert expected_calibration_error(pp, y) < 0.05


def test_prediction_fields_are_consistent(fitted: Fitted) -> None:
    spec = fitted.train_specs[0]
    pred = fitted.model.predict(spec)
    assert isinstance(pred, Prediction)
    assert pred.p_ci90[0] <= pred.p_mean <= pred.p_ci90[1]
    assert pred.p_ci90[1] - pred.p_ci90[0] > 0
    assert math.isclose(pred.reward_mean, pred.p_mean)
    assert math.isclose(pred.reward_var, pred.p_mean * (1 - pred.p_mean))
    assert pred.n_obs >= 4
    assert pred.source == "irt_v1"


def test_superset_never_easier(fitted: Fitted) -> None:
    world, model = fitted.world, fitted.model
    rng = np.random.default_rng(5)
    unseen = make_world(77, n_repos=1, units_per_repo=10)
    for _ in range(40):
        repo = sorted(world.units)[int(rng.integers(0, 3))]
        units = [str(u) for u in rng.choice(world.units[repo], size=6, replace=False)]
        units += unseen.all_units()[:2]  # unseen units use the feature prior
        hint = int(rng.integers(0, 3))
        prev = 1.0
        for k in range(1, len(units) + 1):
            p = model.predict(make_spec(world, repo, units[:k], hint), "v1").p_mean
            assert p <= prev + 1e-12
            prev = p
        # knob monotonicity: more hints are never harder (hint_level is harder_down)
        low = model.predict(make_spec(world, repo, units[:3], 0), "v1").p_mean
        high = model.predict(make_spec(world, repo, units[:3], 2), "v1").p_mean
        assert high >= low


def test_online_update_moves_theta_the_right_way() -> None:
    world = make_world(3, n_repos=1, units_per_repo=10)
    spec = make_spec(world, sorted(world.units)[0], world.all_units()[:2])
    smap = spec_map([spec])

    def rollouts(solved: bool) -> list[RolloutResult]:
        return [
            RolloutResult(
                task_id=task_id(spec),
                policy_version="v0",
                rollout_id=f"r{i}",
                units=[
                    RolloutUnit(unit_id=u, outcome="solved" if solved else "unsolved")
                    for u in spec.unit_ids
                ],
            )
            for i in range(8)
        ]

    up, down = IrtModel(config(), world.info), IrtModel(config(), world.info)
    for m in (up, down):
        m.advance("v0", 0)
    theta0, sd0 = up.ability("v0")
    up.observe(rollouts(True), smap)
    down.observe(rollouts(False), smap)
    assert up.ability("v0")[0] > theta0 > down.ability("v0")[0]
    assert up.ability("v0")[1] < sd0
    # unit difficulty moves the opposite way
    u = spec.unit_ids[0]
    b_up, b_down = up.unit_difficulty(u), down.unit_difficulty(u)
    assert b_up is not None and b_down is not None and b_up[0] < b_down[0]
    assert up.predict(spec).p_mean > down.predict(spec).p_mean


def test_refit_improves_log_loss() -> None:
    world = make_world(4)
    world.theta = dict(zip(VERSIONS, THETAS, strict=True))
    model = IrtModel(config(), world.info, seed=0)
    train(world, model, seed=4, n_specs=120)
    rng = np.random.default_rng(44)
    specs = random_specs(world, 200, rng)
    results = simulate(world, specs, "v2", 6, rng)
    y = [pass_outcome(r) for r in results]

    def held_out_loss() -> float:
        return log_loss(np.repeat([model.predict(s, "v2").p_mean for s in specs], 6), y)

    before = held_out_loss()
    report = model.refit()
    assert report.kind == "refit"
    assert report.metrics["nll_after_per_obs"] <= report.metrics["nll_before_per_obs"]
    assert held_out_loss() < before


def test_auto_refit_triggers() -> None:
    world = make_world(5, n_repos=1, units_per_repo=20)
    world.theta = {"v0": 0.0, "v1": 0.5}
    model = IrtModel(config(refit_every_unit_obs=200), world.info)
    model.advance("v0", 0)
    rng = np.random.default_rng(0)
    specs = random_specs(world, 30, rng)
    model.observe(simulate(world, specs, "v0", 4, rng), spec_map(specs))
    assert model.last_report is not None and model.last_report.kind == "refit"
    model.observe(simulate(world, specs[:1], "v0", 1, rng), spec_map(specs))
    assert model.last_report is not None and model.last_report.kind == "online"
    model.advance("v1", 100)  # pending observations => refit on advance
    assert model.last_report is not None and model.last_report.kind == "refit"


def test_infra_errors_are_excluded_and_error_units_dropped() -> None:
    world = make_world(6, n_repos=1, units_per_repo=10)
    world.theta = {"v0": 0.0}
    spec = make_spec(world, sorted(world.units)[0], world.all_units()[:3])
    smap = spec_map([spec])
    model = IrtModel(config(), world.info)
    model.advance("v0", 0)
    infra = RolloutResult(
        task_id=task_id(spec),
        policy_version="v0",
        rollout_id="x",
        reward=0.0,
        units=[RolloutUnit(unit_id=u, outcome="unsolved") for u in spec.unit_ids],
        infra_error=True,
        infra_error_kind="verifier_timeout",
    )
    before = model.state_dict()
    model.observe([infra], smap)
    assert model.n_unit_observations == 0
    assert model.state_dict() == before
    partial = RolloutResult(
        task_id=task_id(spec),
        policy_version="v0",
        rollout_id="y",
        units=[
            RolloutUnit(unit_id=spec.unit_ids[0], outcome="error"),
            RolloutUnit(unit_id=spec.unit_ids[1], outcome="solved"),
            RolloutUnit(unit_id=spec.unit_ids[2], outcome="unsolved"),
        ],
    )
    model.observe([partial], smap)
    assert model.n_unit_observations == 2
    assert model.predict(spec).n_obs == 1


def test_missing_spec_raises() -> None:
    world = make_world(6, n_repos=1, units_per_repo=5)
    world.theta = {"v0": 0.0}
    spec = make_spec(world, sorted(world.units)[0], world.all_units()[:1])
    result = simulate(world, [spec], "v0", 1, np.random.default_rng(0))
    with pytest.raises(NotFoundError):
        IrtModel(config(), world.info).observe(result, {})


def test_state_round_trip_is_exact(fitted: Fitted) -> None:
    model = fitted.model
    state = model.state_dict()
    restored = IrtModel(config(), fitted.world.info, seed=0)
    restored.load_state_dict(json.loads(json.dumps(state)))
    assert restored.state_dict() == state
    for spec in fitted.train_specs[:20]:
        assert restored.predict(spec, "v1") == model.predict(spec, "v1")
    # learning continues identically after the round trip
    _, results, smap = fitted.batches[0]
    clone = IrtModel(config(), fitted.world.info, seed=0)
    clone.load_state_dict(json.loads(json.dumps(state)))
    clone.observe(results, smap)
    restored.observe(results, smap)
    assert clone.state_dict() == restored.state_dict()


def test_same_seed_same_outputs() -> None:
    def run() -> tuple[dict[str, JsonValue], list[Prediction], float]:
        world = make_world(8, n_repos=2, units_per_repo=15)
        world.theta = dict(zip(VERSIONS, THETAS, strict=True))
        model = IrtModel(config(), world.info, seed=3)
        out = train(world, model, seed=8, n_specs=40)
        model.refit()
        preds = [model.predict(s) for s in out.train_specs[:10]]
        draw = model.sample(np.random.default_rng(1)).pass_probability(out.train_specs[0], "v2")
        return model.state_dict(), preds, draw

    assert run() == run()


def test_posterior_sample_is_shared_and_order_independent(fitted: Fitted) -> None:
    model = fitted.model
    specs = fitted.train_specs[:5]
    s1 = model.sample(np.random.default_rng(7))
    s2 = model.sample(np.random.default_rng(7))
    forward = [s1.pass_probability(s, "v2") for s in specs]
    backward = [s2.pass_probability(s, "v2") for s in reversed(specs)][::-1]
    assert forward == backward
    other = model.sample(np.random.default_rng(8))
    assert [other.pass_probability(s, "v2") for s in specs] != forward
    # draws scatter around the predictive mean
    spec = specs[0]
    draws = [
        model.sample(np.random.default_rng(i)).pass_probability(spec, "v2") for i in range(300)
    ]
    pred = model.predict(spec, "v2")
    assert abs(float(np.mean(draws)) - pred.p_mean) < 0.05
    # a draw is a snapshot: later learning does not change it
    snap = model.sample(np.random.default_rng(9))
    p_before = snap.pass_probability(spec, "v2")
    clone = IrtModel(config(), fitted.world.info, seed=0)
    clone.load_state_dict(model.state_dict())
    snap2 = clone.sample(np.random.default_rng(9))
    _, results, smap = fitted.batches[1]
    clone.observe(results, smap)
    assert snap2.pass_probability(spec, "v2") == p_before


def test_unrelated_chain_gets_population_prior(fitted: Fitted) -> None:
    model = IrtModel(config(), fitted.world.info)
    model.load_state_dict(fitted.model.state_dict())
    model.advance("other-model", 0, new_chain=True)
    mean, sd = model.ability("other-model")
    assert mean == 0.0 and sd == pytest.approx(1.5)
    model.advance("calibrated", 0, new_chain=True, prior_mean=0.7, prior_sd=0.2)
    assert model.ability("calibrated") == pytest.approx((0.7, 0.2))
    child_mean, child_sd = model.ability("v2")
    model.advance("v3", 500, parent="v2")
    assert model.current_version == "v3"
    assert model.ability("v3")[0] == pytest.approx(child_mean)
    assert model.ability("v3")[1] > child_sd
    with pytest.raises(NotFoundError):
        model.advance("v4", 10, parent="nope")


def test_unknown_version_predicts_from_population_prior() -> None:
    world = make_world(9, n_repos=1, units_per_repo=5)
    model = IrtModel(config(), world.info)
    spec = make_spec(world, sorted(world.units)[0], world.all_units()[:2])
    pred = model.predict(spec, "never-seen")
    assert 0.0 < pred.p_mean < 1.0
    assert pred.p_ci90[1] - pred.p_ci90[0] > 0.3  # wide: no data at all


def test_fraction_and_opaque_compositions() -> None:
    world = make_world(10, n_repos=1, units_per_repo=10)
    repo = sorted(world.units)[0]
    info = StaticUnitInfo(
        world.features,
        {
            "frac": FamilyMeta(composition="fraction"),
            "imported": FamilyMeta(composition="opaque"),
        },
    )
    model = IrtModel(config(), info)
    model.advance("v0", 0)
    units = world.all_units()[:4]
    frac = VariantSpec.create(
        repo_id=repo, repo_asset_version="ra-0", family="frac", family_version="1", unit_ids=units
    )
    pred = model.predict(frac)
    assert pred.reward_mean > pred.p_mean  # mean fraction exceeds P(all solved)
    assert 0 < pred.reward_var < 0.25
    opaque = VariantSpec.create(
        repo_id=repo,
        repo_asset_version="ra-0",
        family="imported",
        family_version="1",
        unit_ids=[units[0]],
    )
    tid = task_id(opaque)
    results = [
        RolloutResult(task_id=tid, policy_version="v0", rollout_id=f"o{i}", reward=1.0)
        for i in range(12)
    ]
    model.observe(results, {tid: opaque})
    pred_o = model.predict(opaque)
    assert pred_o.source == "blend"
    assert pred_o.p_mean > 0.7
    assert pred_o.n_obs == 12


def test_misfit_guard_blends_beta_fallback() -> None:
    # The world says these tasks are easy, but they always fail (e.g. a broken environment):
    # with refits disabled the rolling ECE exceeds max_ece and predictions blend the Beta.
    world = make_world(11, n_repos=1, units_per_repo=10)
    world.theta = {"v0": 3.0}
    repo = sorted(world.units)[0]
    model = IrtModel(config(), world.info, auto_refit=False)
    model.advance("v0", 0, prior_mean=3.0, prior_sd=0.01)
    specs = [make_spec(world, repo, [u]) for u in world.all_units()]
    smap = spec_map(specs)
    failing = [
        RolloutResult(
            task_id=task_id(s),
            policy_version="v0",
            rollout_id=f"f{i}-{j}",
            units=[RolloutUnit(unit_id=s.unit_ids[0], outcome="unsolved")],
        )
        for i, s in enumerate(specs)
        for j in range(12)
    ]
    model.observe(failing, smap)
    assert model.miscalibrated_groups() == [f"{repo}/{FAMILY}"]
    pred = model.predict(specs[0])
    assert pred.source == "blend"
    model.refit()
    assert model.miscalibrated_groups() == []


def test_skill_groups_are_rejected() -> None:
    with pytest.raises(ConfigError, match="skill_groups"):
        IrtModel(config(skill_groups=["family"]))
