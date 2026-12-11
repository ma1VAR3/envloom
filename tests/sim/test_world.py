"""Ground-truth generation: determinism, schema validity and the documented structure."""

import math

import numpy as np
import pytest

from envloom.ids import canonical_json
from envloom.onboarding.asset_version import repo_asset_version
from envloom.schemas.unit import Unit
from envloom.sim import (
    SYNTHETIC_FAMILY,
    Misspecification,
    SimWorld,
    WorldConfig,
    load_value,
)


def _dump(world: SimWorld) -> bytes:
    return canonical_json(
        {
            "repos": [r.model_dump(mode="json") for r in world.repos],
            "units": [u.model_dump(mode="json") for u in world.units],
            "truth": world.truth.model_dump(mode="json"),
        }
    )


def test_same_config_gives_identical_world() -> None:
    cfg = WorldConfig(seed=5, n_repos=2, units_per_repo=10)
    assert _dump(SimWorld.generate(cfg)) == _dump(SimWorld.generate(cfg))
    assert _dump(SimWorld.generate(cfg)) != _dump(
        SimWorld.generate(cfg.model_copy(update={"seed": 6}))
    )


def test_adding_a_repo_keeps_existing_ones() -> None:
    small = SimWorld.generate(WorldConfig(seed=5, n_repos=2, units_per_repo=10))
    big = SimWorld.generate(WorldConfig(seed=5, n_repos=3, units_per_repo=10))
    assert small.units == big.units[: len(small.units)]
    assert small.truth.units == big.truth.units[: len(small.units)]


def test_units_are_valid_synthetic_records(world: SimWorld) -> None:
    assert len(world.repos) == 3 and len(world.units) == 36
    assert len({u.unit_id for u in world.units}) == 36
    for profile in world.repos:
        rav = repo_asset_version(profile)
        units = world.units_of(profile.repo_id)
        assert units and all(u.repo_asset_version == rav for u in units)
        assert profile.status == "accepted" and profile.source.url.startswith("synthetic://")
    for unit in world.units:
        assert Unit.model_validate(unit.model_dump(mode="json")) == unit
        assert unit.family == SYNTHETIC_FAMILY and unit.status == "validated"
        assert set(unit.features) == {"size", "complexity", "n_tests", "op", "hidden"}
        assert (unit.observability == "hidden") == unit.features["hidden"]
        assert unit.locus is not None and unit.exclusivity_keys == [unit.locus.qualname]


def test_some_units_share_a_function() -> None:
    world = SimWorld.generate(WorldConfig(seed=1, n_repos=1, units_per_repo=30))
    keys = [u.exclusivity_keys[0] for u in world.units]
    assert len(set(keys)) < len(keys)


def test_difficulty_follows_the_feature_model() -> None:
    cfg = WorldConfig(seed=3, n_repos=4, units_per_repo=500, sigma_b=0.0)
    world = SimWorld.generate(cfg)
    for t in world.truth.units:
        assert t.b == pytest.approx(t.feature_part + world.true_rho(t.repo_id))
        assert t.a == 1.0 and t.skill == 0
    noisy = SimWorld.generate(cfg.model_copy(update={"sigma_b": 1.0}))
    resid = np.array([t.b - t.feature_part - noisy.true_rho(t.repo_id) for t in noisy.truth.units])
    assert abs(resid.mean()) < 0.1 and resid.std() == pytest.approx(1.0, abs=0.07)


def test_weights_have_documented_signs_and_can_be_given() -> None:
    w = SimWorld.generate(WorldConfig(seed=2)).truth.weights
    assert w["size"] >= 0 and w["complexity"] >= 0 and w["hidden"] >= 0 and w["log_n_tests"] <= 0
    given = SimWorld.generate(WorldConfig(seed=2, weights={"size": 2.0})).truth.weights
    assert given["size"] == 2.0 and given["complexity"] == w["complexity"]
    with pytest.raises(ValueError, match="unknown feature weights"):
        SimWorld.generate(WorldConfig(weights={"nope": 1.0}))


def test_misspecification_switches() -> None:
    base = SimWorld.generate(WorldConfig(seed=4, n_repos=1, units_per_repo=50))
    mis = SimWorld.generate(
        WorldConfig(
            seed=4,
            n_repos=1,
            units_per_repo=50,
            misspec=Misspecification(discrimination_sd=0.5, interaction_sd=1.0, n_skills=3),
        )
    )
    assert {t.a for t in base.truth.units} == {1.0}
    assert len({round(t.a, 6) for t in mis.truth.units}) > 10
    assert {t.skill for t in mis.truth.units} == {0, 1, 2}
    a, b = mis.units[0].unit_id, mis.units[1].unit_id
    assert mis.interaction(a, b) == mis.interaction(b, a) != 0.0
    assert base.interaction(a, b) == 0.0


def test_task_terms() -> None:
    world = SimWorld.generate(WorldConfig(seed=4, n_repos=1, units_per_repo=4))
    assert world.task_residual("vs-0000000000000001") == world.task_residual("vs-0000000000000001")
    assert world.knob_shift({}) == pytest.approx(0.3)  # stated_count defaults to true
    assert world.knob_shift({"hint_level": 2, "stated_count": False, "decoys": 1}) == (
        pytest.approx(2 * 0.6 - 0.4)
    )
    with pytest.raises(ValueError):
        world.knobs({"unknown": 1})
    assert world.load_term(1) == 0.0 and world.load_term(3) == pytest.approx(0.3 * math.log(3))


def test_load_shapes() -> None:
    assert load_value(1, "linear") == load_value(1, "sqrt") == load_value(1) == 0.0
    assert load_value(4, "linear") == 3.0 and load_value(4, "sqrt") == 1.0
    with pytest.raises(ValueError):
        load_value(0)
