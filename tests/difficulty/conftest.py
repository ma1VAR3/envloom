"""Shared fixtures: a simulated world and an IRT model fitted on it."""

from dataclasses import dataclass

import numpy as np
import pytest

from envloom.config.models import DifficultyConfig, DifficultyPriors
from envloom.difficulty.irt import IrtModel
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec
from tests.difficulty._truth import World, make_world, random_specs, simulate, spec_map

VERSIONS = ("v0", "v1", "v2")
THETAS = (-0.5, 0.3, 1.0)


def config(**overrides: object) -> DifficultyConfig:
    """Test config: a random-walk scale that lets theta move 0.8 per 1k steps."""
    priors = DifficultyPriors(tau_per_1k_steps=1.0)
    data: dict[str, object] = {"priors": priors, "refit_every_unit_obs": 10**9}
    data.update(overrides)
    return DifficultyConfig.model_validate(data)


@dataclass
class Fitted:
    world: World
    model: IrtModel
    train_specs: list[VariantSpec]
    batches: list[tuple[str, list[RolloutResult], dict[str, VariantSpec]]]


def train(world: World, model: IrtModel, seed: int, n_specs: int = 200) -> Fitted:
    """Advance through VERSIONS, observing 4 rollouts of n_specs random specs per version."""
    rng = np.random.default_rng(seed)
    all_specs: list[VariantSpec] = []
    batches = []
    for v in VERSIONS:
        model.advance(v, 1000)
        specs = random_specs(world, n_specs, rng)
        all_specs += specs
        res = simulate(world, specs, v, 4, rng)
        smap = spec_map(specs)
        for k in range(0, len(res), 64):
            model.observe(res[k : k + 64], smap)
            batches.append((v, res[k : k + 64], smap))
    return Fitted(world, model, all_specs, batches)


@pytest.fixture(scope="module")
def fitted() -> Fitted:
    """A 3-repo x 40-unit world, 3 versions x 200 specs x 4 rollouts, refitted once."""
    world = make_world(1)
    world.theta = dict(zip(VERSIONS, THETAS, strict=True))
    model = IrtModel(config(), world.info, seed=0)
    out = train(world, model, seed=0)
    model.refit()
    return out
