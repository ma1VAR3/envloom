"""Teachers on simulated students (envloom.sim.teaching)."""

import math

import numpy as np
import pytest

from envloom.config.models import TeacherConfig
from envloom.sim import SimulatedStudent, SimWorld, StudentConfig, TrainingCurve, WorldConfig
from envloom.sim.family import stub_task_id
from envloom.sim.teaching import (
    BandStubTeacher,
    SimTeacherContext,
    TeacherLoopConfig,
    TeacherLoopStats,
    UniformTeacher,
    run_teacher_loop,
    sim_difficulty_model,
)
from envloom.teacher import BanditTeacher, Teacher, TeacherContext


def _student(world: SimWorld, seed: int = 1, transfer: float = 0.5) -> SimulatedStudent:
    curve = TrainingCurve(theta0=-1.0, gain=2.0, scale=150.0, transfer=transfer)
    return SimulatedStudent(world, StudentConfig(seed=seed, curve=curve))


def test_context_protocol_and_archive(world: SimWorld) -> None:
    ids = list(world.repo_ids)
    ctx = SimTeacherContext(world, holdout_repos=[ids[-1]])
    assert isinstance(ctx, TeacherContext)
    assert ctx.training_repos() == sorted(ids[:-1]) and ctx.holdout_repos() == [ids[-1]]
    assert ctx.family_mix() == {"synthetic": 1.0}
    assert ctx.units(ids[0], "other") == []
    with pytest.raises(KeyError):
        ctx.family("other")
    teacher = UniformTeacher(ctx)
    assert isinstance(teacher, Teacher)
    spec = teacher._random(1, np.random.default_rng(0))[0]
    tid = ctx.prefetch(spec)
    assert [c.task_id for c in ctx.ready()] == [tid] and not ctx.archive()
    assert ctx.materialize(spec) == tid == stub_task_id(spec)
    assert not ctx.ready() and ctx.spec_of(tid) == spec
    assert ctx.prefetch(spec) == tid and not ctx.ready()


def test_run_teacher_loop_with_every_teacher(world: SimWorld) -> None:
    cfg = TeacherLoopConfig(steps=3, groups_per_step=6, group_size=4, prefetch=4)
    for make in (UniformTeacher, BandStubTeacher, BanditTeacher):
        ctx = SimTeacherContext(world, holdout_repos=[world.repo_ids[-1]])
        teacher = make(ctx)
        stats = run_teacher_loop(teacher, ctx, _student(world), sim_difficulty_model(world), cfg)
        assert isinstance(stats, TeacherLoopStats)
        assert stats.groups == 18 and stats.rollouts == 72
        assert stats.holdout_gap is not None and math.isfinite(stats.holdout_gap)
    assert stats.teacher == "BanditTeacher" and stats.probe_rollouts > 0


@pytest.mark.slow
def test_bandit_teacher_beats_the_baselines_at_equal_budget() -> None:
    """docs/07 vs the Phase 2 stub and uniform sampling (numbers in docs/07 §11)."""
    out: dict[str, list[TeacherLoopStats]] = {}
    for seed in (1, 2, 3):
        world = SimWorld.generate(WorldConfig(seed=seed, n_repos=6))
        for name in ("uniform", "band_stub", "bandit"):
            ctx = SimTeacherContext(world, holdout_repos=[world.repo_ids[-1]])
            teacher: Teacher
            if name == "uniform":
                teacher = UniformTeacher(ctx)
            elif name == "band_stub":
                teacher = BandStubTeacher(ctx)
            else:
                teacher = BanditTeacher(ctx, TeacherConfig(), seed=seed)
            stats = run_teacher_loop(
                teacher,
                ctx,
                _student(world, seed + 10),
                sim_difficulty_model(world),
                TeacherLoopConfig(seed=seed),
                name=name,
            )
            out.setdefault(name, []).append(stats)

    def mean(name: str, key: str) -> float:
        return sum(float(getattr(s, key)) for s in out[name]) / len(out[name])

    assert mean("bandit", "zero_variance_share") < 0.5 * mean("uniform", "zero_variance_share")
    assert mean("bandit", "zero_variance_share") <= mean("band_stub", "zero_variance_share") + 0.02
    assert mean("bandit", "theta_gain") > mean("uniform", "theta_gain")
    assert mean("bandit", "repo_coverage") == 1.0
    assert mean("bandit", "max_repo_share") < mean("band_stub", "max_repo_share")
    assert mean("bandit", "units_covered") >= mean("band_stub", "units_covered")
