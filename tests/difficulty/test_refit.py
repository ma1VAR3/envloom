"""The refit objective's analytic gradient matches finite differences."""

import numpy as np
import pytest

from envloom.difficulty._refit import RefitParams, _Objective, run_refit
from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.variant import VariantSpec
from tests.difficulty._truth import make_world, random_specs, simulate, spec_map
from tests.difficulty.conftest import config


def _small_model(task_sd: float) -> IrtModel:
    world = make_world(41, n_repos=2, units_per_repo=8)
    world.theta = {"v0": 0.0, "v1": 0.5}
    model = IrtModel(config(priors={"task_sd": task_sd, "tau_per_1k_steps": 1.0}), world.info)
    rng = np.random.default_rng(0)
    for v in ("v0", "v1"):
        model.advance(v, 300)
        specs = random_specs(world, 12, rng, max_units=4)
        results = simulate(world, specs, v, 3, rng)
        # force some regressions so the regression sub-model has data
        results = [
            r.model_copy(update={"regressions": 1}) if i % 7 == 0 else r
            for i, r in enumerate(results)
        ]
        model.observe(results, spec_map(specs))
    return model


@pytest.mark.parametrize("task_sd", [0.3, 0.0])
def test_gradient_matches_finite_differences(task_sd: float) -> None:
    model = _small_model(task_sd)
    data = model._refit_data()
    rng = np.random.default_rng(1)
    start = RefitParams(
        theta=model._theta.a.copy(),
        b=model._b.a.copy(),
        c=model._c.a.copy() if task_sd > 0 else np.zeros(len(model._c)),
        rho=model._rho.a.copy(),
        w=model._w.a.copy(),
        k_raw=model._k_raw.a.copy(),
        k_reg=model._k_reg.a.copy(),
        lam_raw=model._lam_raw.a.copy(),
        g0=model._g0.a.copy(),
        gv=model._gv.a.copy(),
        gn=model._gn.a.copy(),
    )
    obj = _Objective(data, start, fit_c=task_sd > 0)
    x = start.pack(task_sd > 0) + rng.normal(0, 0.3, len(start.pack(task_sd > 0)))
    _, grad = obj(x)
    eps = 1e-6
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = eps
        numeric = (obj(x + e)[0] - obj(x - e)[0]) / (2 * eps)
        assert grad[i] == pytest.approx(numeric, rel=1e-4, abs=1e-4), i
    result = run_refit(data, start)
    assert result.nll_after <= result.nll_before
    assert np.all(result.b_var > 0) and np.all(result.theta_var > 0)


def test_opaque_soft_labels_are_accepted() -> None:
    model = IrtModel(config(), StaticUnitInfo({}, {"imp": FamilyMeta(composition="opaque")}))
    model.advance("v0", 0)
    spec = VariantSpec.create(
        repo_id="r", repo_asset_version="ra-0", family="imp", family_version="1", unit_ids=["u-1"]
    )
    tid = "t-" + "0" * 16
    results = [
        RolloutResult(task_id=tid, policy_version="v0", rollout_id=f"{i}", reward=0.25)
        for i in range(10)
    ] + [
        RolloutResult(
            task_id=tid,
            policy_version="v0",
            rollout_id="u",
            units=[RolloutUnit(unit_id="u-1", outcome="solved")],
        )
    ]
    model.observe(results, {tid: spec})
    report = model.refit()
    assert report.n_observations == 11
    assert model.predict(spec).p_mean < 0.6
