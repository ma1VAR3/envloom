"""Batched queries (``IrtModel.predict_many``, ``IrtPosteriorSample.pass_probabilities``)."""

from dataclasses import dataclass, field

import numpy as np

from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.schemas.variant import VariantSpec
from tests.difficulty._truth import make_world
from tests.difficulty.conftest import Fitted, config


@dataclass(frozen=True)
class _Draft:
    repo_id: str
    family: str
    unit_ids: tuple[str, ...]
    knobs: dict[str, int] = field(default_factory=dict)
    variant_id: str = ""


def _mixed_specs(fitted: Fitted) -> list[VariantSpec]:
    # Observed training specs plus unbuilt variants of different sizes and knobs.
    world = fitted.world
    repo = sorted(world.units)[0]
    units = world.units[repo]
    fresh = [
        VariantSpec.create(
            repo_id=repo,
            repo_asset_version="ra-000000000000",
            family="bugfix",
            family_version="1",
            unit_ids=units[i : i + k],
            knobs={"hint_level": i % 3},
        )
        for k in (1, 2, 4)
        for i in range(0, 12, 3)
    ]
    return [*fitted.train_specs[:40], *fresh]


def test_predict_many_matches_predict(fitted: Fitted) -> None:
    model = fitted.model
    specs = _mixed_specs(fitted)
    batched = model.predict_many(specs, "v2")
    single = [model.predict(s, "v2") for s in specs]
    for b, s in zip(batched, single, strict=True):
        assert np.isclose(b.p_mean, s.p_mean, rtol=0, atol=1e-12)
        assert np.allclose(b.p_ci90, s.p_ci90, rtol=0, atol=1e-12)
        assert np.isclose(b.reward_var, s.reward_var, rtol=0, atol=1e-12)
        assert (b.n_obs, b.source) == (s.n_obs, s.source)
    assert model.predict_many([]) == []


def test_pass_probabilities_match_single_queries(fitted: Fitted) -> None:
    specs = _mixed_specs(fitted)
    draw = fitted.model.sample(np.random.default_rng(3))
    batched = draw.pass_probabilities(specs, "v2")
    single = np.array([draw.pass_probability(s, "v2") for s in specs])
    assert np.allclose(batched, single, rtol=0, atol=1e-12)
    assert draw.pass_probabilities([], "v2").shape == (0,)


def test_drafts_are_predicted_like_unbuilt_specs(fitted: Fitted) -> None:
    model = fitted.model
    repo = sorted(fitted.world.units)[1]
    units = tuple(sorted(fitted.world.units[repo][:3]))
    spec = VariantSpec.create(
        repo_id=repo,
        repo_asset_version="ra-000000000000",
        family="bugfix",
        family_version="1",
        unit_ids=units,
        knobs={"hint_level": 1},
    )
    draft = _Draft(repo, "bugfix", units, {"hint_level": 1})
    assert model.predict_many([draft])[0].p_mean == model.predict(spec).p_mean
    draw = model.sample(np.random.default_rng(5))
    assert draw.pass_probabilities([draft], "v2")[0] == draw.pass_probability(spec, "v2")


def test_fraction_composition_batched() -> None:
    world = make_world(10, n_repos=1, units_per_repo=10)
    repo = sorted(world.units)[0]
    info = StaticUnitInfo(world.features, {"frac": FamilyMeta(composition="fraction")})
    model = IrtModel(config(), info)
    model.advance("v0", 0)
    specs = [
        VariantSpec.create(
            repo_id=repo,
            repo_asset_version="ra-0",
            family="frac",
            family_version="1",
            unit_ids=world.all_units()[i : i + 3],
        )
        for i in range(5)
    ]
    for b, s in zip(model.predict_many(specs), [model.predict(x) for x in specs], strict=True):
        assert np.isclose(b.reward_mean, s.reward_mean, rtol=0, atol=1e-12)
        assert np.isclose(b.reward_var, s.reward_var, rtol=0, atol=1e-12)
