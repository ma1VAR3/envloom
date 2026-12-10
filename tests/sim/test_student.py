"""Simulated students: determinism, schema, statistics and learning curves."""

import math

import numpy as np
import pytest

from envloom.ids import canonical_json
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.sim import (
    FixedCurve,
    ScheduledCurve,
    SimulatedStudent,
    SimWorld,
    StudentConfig,
    TrainingCurve,
    WorldConfig,
    stub_task_id,
)


def _spec(
    world: SimWorld, repo: int = 0, n: int = 1, start: int = 0, **knobs: int | bool
) -> VariantSpec:
    """A valid spec with ``n`` units of one repo (one unit per function)."""
    chosen: list[Unit] = []
    keys: set[str] = set()
    for unit in world.units_of(world.repo_ids[repo])[start:]:
        if keys.isdisjoint(unit.exclusivity_keys):
            chosen.append(unit)
            keys.update(unit.exclusivity_keys)
        if len(chosen) == n:
            break
    first = chosen[0]
    return VariantSpec.create(
        repo_id=first.repo_id,
        repo_asset_version=first.repo_asset_version,
        family="synthetic",
        family_version="1",
        unit_ids=[u.unit_id for u in chosen],
        knobs=knobs,
    )


def _dump(results: list[RolloutResult]) -> bytes:
    return canonical_json([r.model_dump(mode="json") for r in results])


def test_same_seed_same_calls_give_identical_results(world: SimWorld) -> None:
    specs = [_spec(world, r, n) for r in range(3) for n in (1, 3)]

    def run(seed: int) -> bytes:
        student = SimulatedStudent(world, StudentConfig(seed=seed, curve=TrainingCurve()))
        out = student.run(specs, group_size=4)
        student.train(out)
        student.advance()
        return _dump(out + student.run(specs, group_size=4))

    assert run(1) == run(1)
    assert run(1) != run(2)


def test_results_follow_the_rollout_schema(world: SimWorld) -> None:
    spec = _spec(world, n=3)
    student = SimulatedStudent(world, StudentConfig(seed=3, curve=FixedCurve(theta=1.0)))
    results = student.rollouts(spec, 16)
    assert len({r.rollout_id for r in results}) == 16
    assert {r.group_id for r in results} == {"sim-g000000000"}
    for r in results:
        assert RolloutResult.model_validate_json(r.model_dump_json()) == r
        assert r.task_id == stub_task_id(spec) and r.policy_version == "sim-v0"
        assert [u.unit_id for u in r.units] == list(spec.unit_ids)
        all_solved = all(u.outcome == "solved" for u in r.units)
        assert r.reward == (1.0 if all_solved and r.regressions == 0 else 0.0)
        assert not r.infra_error and r.usable_for_learning
    assert student.rollouts(spec, 2, group_id="g")[0].group_id == "g"


def test_fraction_reward(world: SimWorld) -> None:
    student = SimulatedStudent(world, StudentConfig(reward_mode="fraction"))
    for r in student.rollouts(_spec(world, n=4), 20):
        solved = sum(u.outcome == "solved" for u in r.units)
        assert r.reward == pytest.approx(solved / 4)


def test_infra_errors_are_injected_and_ignored_by_training(world: SimWorld) -> None:
    student = SimulatedStudent(
        world,
        StudentConfig(
            infra_error_rate=1.0, infra_error_kind="verifier_crash", curve=TrainingCurve()
        ),
    )
    results = student.rollouts(_spec(world, n=2), 8)
    assert all(r.infra_error and r.infra_error_kind == "verifier_crash" for r in results)
    assert all(u.outcome == "error" for r in results for u in r.units)
    assert student.train(results) == 0.0


@pytest.mark.parametrize(
    ("n_units", "knobs"),
    [(1, {}), (2, {"hint_level": 2}), (3, {"decoys": 2, "stated_count": False})],
)
def test_empirical_rates_match_true_probabilities(
    world: SimWorld, n_units: int, knobs: dict[str, int | bool]
) -> None:
    spec = _spec(world, repo=1, n=n_units, **knobs)
    student = SimulatedStudent(world, StudentConfig(seed=7, curve=FixedCurve(theta=0.8)))
    n = 4000
    results = student.rollouts(spec, n)
    p = student.pass_probability(spec)
    emp = float(np.mean([r.reward for r in results]))
    assert abs(emp - p) < 4 * math.sqrt(p * (1 - p) / n) + 1e-3
    for uid, q in student.unit_success_probability(spec).items():
        rate = np.mean(
            [u.outcome == "solved" for r in results for u in r.units if u.unit_id == uid]
        )
        assert abs(rate - q) < 4 * math.sqrt(q * (1 - q) / n) + 1e-3


def test_rollout_effect_correlates_units(world: SimWorld) -> None:
    """With sigma_eta > 0 the joint pass rate exceeds the product of marginals (docs/06 §2.1)."""
    spec = _spec(world, n=3)
    student = SimulatedStudent(world, StudentConfig(curve=FixedCurve(theta=1.0)))
    marg = student.unit_success_probability(spec)
    clean = world.no_regression_probability(3, spec.knobs, student.true_theta(repo_id=spec.repo_id))
    assert student.pass_probability(spec) > clean * math.prod(marg.values())


def test_true_model_is_monotone_in_knobs_and_units(world: SimWorld) -> None:
    student = SimulatedStudent(world)
    p = student.pass_probability
    assert p(_spec(world, hint_level=2)) > p(_spec(world, hint_level=1)) > p(_spec(world))
    assert p(_spec(world, decoys=2)) < p(_spec(world))
    assert p(_spec(world, stated_count=False)) < p(_spec(world, stated_count=True))
    assert p(_spec(world, n=3)) < p(_spec(world, n=2)) < p(_spec(world, n=1))


def test_fixed_and_scheduled_curves(world: SimWorld) -> None:
    fixed = SimulatedStudent(world, StudentConfig(curve=FixedCurve(theta=0.4)))
    fixed.advance()
    assert fixed.true_theta("sim-v0") == fixed.true_theta("sim-v1") == pytest.approx(0.4)

    sched = SimulatedStudent(world, StudentConfig(curve=ScheduledCurve(thetas=[-1.0, 0.0, 1.5])))
    names = [sched.policy_version] + [sched.advance() for _ in range(3)]
    assert names == ["sim-v0", "sim-v1", "sim-v2", "sim-v3"]
    assert [sched.true_theta(v) for v in names] == pytest.approx([-1.0, 0.0, 1.5, 1.5])
    spec = _spec(world)
    assert sched.pass_probability(spec, "sim-v2") > sched.pass_probability(spec, "sim-v0")
    assert {r.policy_version for r in sched.rollouts(spec, 3, policy_version="sim-v1")} == {
        "sim-v1"
    }
    with pytest.raises(KeyError):
        sched.true_theta("other-v0")


def _mixed_group(student: SimulatedStudent, spec: VariantSpec, gid: str) -> list[RolloutResult]:
    rs = student.rollouts(spec, 2, group_id=gid)
    return [rs[0].model_copy(update={"reward": 1.0}), rs[1].model_copy(update={"reward": 0.0})]


def test_training_curve_learns_from_mixed_groups_with_diminishing_returns(world: SimWorld) -> None:
    curve = TrainingCurve(theta0=0.0, gain=2.0, scale=10.0, transfer=0.25)
    student = SimulatedStudent(world, StudentConfig(curve=curve))
    trained, other = world.repo_ids[0], world.repo_ids[1]
    spec = _spec(world, repo=0)

    flat = student.rollouts(spec, 4)
    flat = [r.model_copy(update={"reward": 0.0}) for r in flat]
    assert student.train(flat) == 0.0  # zero-variance groups carry no signal
    evals = [r.model_copy(update={"is_eval_only": True}) for r in _mixed_group(student, spec, "e")]
    assert student.train(evals) == 0.0

    thetas = [student.true_theta(repo_id=trained)]
    for step in range(3):
        groups = [r for i in range(5) for r in _mixed_group(student, spec, f"s{step}-{i}")]
        assert student.train(groups) == 5.0
        assert student.true_theta(repo_id=trained) == thetas[-1]  # only advance() changes theta
        student.advance()
        thetas.append(student.true_theta(repo_id=trained))
    gains = np.diff(thetas)
    assert np.all(gains > 0) and gains[0] > gains[1] > gains[2]
    v = student.version()
    assert v.experience_all == 15.0 and v.experience_by_repo == {trained: 15.0}
    # Transfer: the untrained repo improves, but less than the trained one.
    assert 0.0 < student.true_theta(repo_id=other) < student.true_theta(repo_id=trained)
    mean = np.mean([student.true_theta(repo_id=r) for r in world.repo_ids])
    assert student.true_theta() == pytest.approx(mean)


def test_full_transfer_and_variance_signal(world: SimWorld) -> None:
    student = SimulatedStudent(
        world, StudentConfig(curve=TrainingCurve(transfer=1.0, signal="variance"))
    )
    spec = _spec(world)
    group = _mixed_group(student, spec, "a") + _mixed_group(student, spec, "a")
    assert student.train(group) == pytest.approx(1.0)  # 4 * var([1, 0, 1, 0])
    student.advance()
    thetas = {student.true_theta(repo_id=r) for r in world.repo_ids}
    assert len(thetas) == 1


def test_walk_and_offsets_are_seeded(world: SimWorld) -> None:
    cfg = StudentConfig(seed=9, walk_sd=0.5, repo_sd=0.5)
    a, b = SimulatedStudent(world, cfg), SimulatedStudent(world, cfg)
    a.advance(), b.advance()
    assert a.version().walk == b.version().walk != 0.0
    repos = world.repo_ids
    assert a.true_theta(repo_id=repos[0]) == b.true_theta(repo_id=repos[0])
    assert a.true_theta(repo_id=repos[0]) != a.true_theta(repo_id=repos[1])


def test_task_records_are_accepted(world: SimWorld) -> None:
    from datetime import UTC, datetime

    from envloom.schemas.task import Task

    spec = _spec(world, n=2)
    task = Task(
        task_id=stub_task_id(spec),
        variant_id=spec.variant_id,
        path="tasks/x",
        materialized_at=datetime(2026, 1, 1, tzinfo=UTC),
        builder_version="test",
        units=list(spec.unit_ids),
        knobs=dict(spec.knobs),
        instruction_sha256="0" * 64,
        verifier_sha256="0" * 64,
    )
    a, b = SimulatedStudent(world), SimulatedStudent(world)
    assert _dump(a.rollouts(task, 5)) == _dump(b.rollouts(spec, 5))
    assert a.pass_probability(task) == b.pass_probability(spec)


@pytest.mark.slow
def test_calibration_over_many_random_specs() -> None:
    """Binned calibration: mean outcome tracks the true probability across 300 random specs."""
    world = SimWorld.generate(WorldConfig(seed=21, n_repos=5, units_per_repo=40))
    student = SimulatedStudent(world, StudentConfig(seed=4, curve=FixedCurve(theta=0.5)))
    rng = np.random.default_rng(0)
    probs, outcomes = [], []
    for _ in range(300):
        spec = _spec(
            world,
            repo=int(rng.integers(5)),
            n=int(rng.integers(1, 4)),
            start=int(rng.integers(0, 30)),
            hint_level=int(rng.integers(3)),
        )
        p = student.pass_probability(spec)
        for r in student.rollouts(spec, 50):
            probs.append(p)
            outcomes.append(r.reward)
    probs_a, out_a = np.array(probs), np.array(outcomes)
    for lo in np.arange(0.0, 1.0, 0.2):
        mask = (probs_a >= lo) & (probs_a < lo + 0.2)
        if mask.sum() > 500:
            assert abs(out_a[mask].mean() - probs_a[mask].mean()) < 0.03
