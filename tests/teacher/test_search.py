"""Model-guided subset search (docs/07 §6)."""

import numpy as np

from envloom.families.base import VariantConstraints
from envloom.seeding import make_rng
from envloom.sim import SimWorld, SyntheticFamily, WorldConfig
from envloom.teacher import KnobSpace
from envloom.teacher.search import Pool, sample_probabilities, subset_search
from tests.teacher.conftest import make_model

BAND = (0.25, 0.75)


def _pool(world: SimWorld, repo: str, constraints: VariantConstraints | None = None) -> Pool:
    family = SyntheticFamily()
    return Pool(
        repo_id=repo,
        family=family.name,
        family_version=family.version,
        units=tuple(world.units_of(repo)),
        constraints=constraints or family.constraints(),
        knob_space=KnobSpace(family),
    )


def test_search_lands_near_the_band(world: SimWorld) -> None:
    model = make_model(world)
    draw = model.sample(make_rng(0, "draw"))
    pools = [_pool(world, r) for r in world.repo_ids]
    rng = make_rng(0, "seeds")
    seeds = [(pools[i % len(pools)], int(rng.integers(0, 40))) for i in range(120)]
    results = subset_search(seeds, draw, "sim-v0", BAND, make_rng(0, "search"))
    found = [r for r in results if r is not None]
    assert len(found) == len(seeds)
    start = sample_probabilities(
        draw, [s[0].draft((s[1],), s[0].knob_space.normalize({}) or {}) for s in seeds], "sim-v0"
    )
    dist_start = np.abs(start - 0.5)
    dist_end = np.abs(np.array([r.p for r in found]) - 0.5)
    assert dist_end.mean() < dist_start.mean()
    assert np.mean([BAND[0] <= p <= BAND[1] for p in start]) < 0.8
    assert np.mean([BAND[0] <= r.p <= BAND[1] for r in found]) > 0.9
    for r in found:
        keys = [k for i in r.members for k in r.pool.keys[i]]
        assert len(keys) == len(set(keys))  # exclusivity
        assert 1 <= len(r.members) <= 5
        spec = r.pool.spec(r.members, r.knobs)
        assert abs(draw.pass_probability(spec, "sim-v0") - r.p) < 1e-12


def test_constraints_are_honored(world: SimWorld) -> None:
    model = make_model(world)
    draw = model.sample(make_rng(1, "draw"))
    cons = VariantConstraints(min_units=2, max_units=3, max_hidden_fraction=0.5, require_visible=1)
    pool = _pool(world, world.repo_ids[0], cons)
    seeds = [(pool, i) for i in range(40)]
    results = subset_search(seeds, draw, "sim-v0", BAND, make_rng(1, "search"), beam_width=4)
    found = [r for r in results if r is not None]
    assert found
    for r in found:
        hidden = sum(pool.hidden[i] for i in r.members)
        assert 2 <= len(r.members) <= 3
        assert hidden <= 0.5 * len(r.members) and len(r.members) - hidden >= 1


def test_knob_moves_rescue_too_hard_units() -> None:
    hard = SimWorld.generate(WorldConfig(seed=5, n_repos=1, units_per_repo=30))
    model = make_model(hard)
    model.advance("weak", 0, new_chain=True, prior_mean=-3.0, prior_sd=0.1)
    draw = model.sample(make_rng(2, "draw"))
    pool = _pool(hard, hard.repo_ids[0])
    seeds = [(pool, i) for i in range(30)]
    results = [
        r for r in subset_search(seeds, draw, "weak", BAND, make_rng(2, "s")) if r is not None
    ]
    eased = [
        r for r in results if r.knobs["hint_level"] != 0 or r.knobs["stated_count"] is not True
    ]
    assert eased, "units too hard on their own must be eased with knobs"
    assert all(r.knobs["hint_level"] in (0, 1, 2) for r in results)


def test_beam_is_at_least_as_close_as_greedy(world: SimWorld) -> None:
    model = make_model(world)
    draw = model.sample(make_rng(3, "draw"))
    pool = _pool(world, world.repo_ids[1])
    seeds = [(pool, i) for i in range(40)]
    greedy = subset_search(seeds, draw, "sim-v0", (0.45, 0.55), make_rng(3, "s"))
    beam = subset_search(seeds, draw, "sim-v0", (0.45, 0.55), make_rng(3, "s"), beam_width=4)
    d_g = np.mean([abs(r.p - 0.5) for r in greedy if r is not None])
    d_b = np.mean([abs(r.p - 0.5) for r in beam if r is not None])
    assert d_b <= d_g + 1e-9
