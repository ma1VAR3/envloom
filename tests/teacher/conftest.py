"""Shared fixtures: a synthetic world, an in-memory teacher context and a model on it."""

import pytest

from envloom.config.models import TeacherConfig
from envloom.difficulty.irt import IrtModel
from envloom.schemas.rollout import RolloutResult
from envloom.seeding import make_rng
from envloom.sim import SimulatedStudent, SimWorld, StudentConfig, TrainingCurve, WorldConfig
from envloom.sim.family import stub_task_id
from envloom.sim.teaching import SimTeacherContext, sim_difficulty_model
from envloom.teacher import BanditTeacher, Proposal, ProposalRequest

WORLD = WorldConfig(seed=7, n_repos=6, units_per_repo=40)


@pytest.fixture(scope="session")
def world() -> SimWorld:
    """Six repos x 40 units."""
    return SimWorld.generate(WORLD)


def make_model(world: SimWorld, version: str = "sim-v0") -> IrtModel:
    """A fresh model with ``version`` as its first policy version."""
    model = sim_difficulty_model(world)
    model.advance(version, 0, new_chain=True)
    return model


def make_teacher(
    world: SimWorld, config: TeacherConfig | None = None, *, holdout: int = 1, **kwargs: object
) -> tuple[BanditTeacher, SimTeacherContext]:
    """A teacher over ``world`` with the last ``holdout`` repos held out."""
    ids = list(world.repo_ids)
    ctx = SimTeacherContext(world, holdout_repos=ids[len(ids) - holdout :] if holdout else [])
    return BanditTeacher(ctx, config, seed=1, **kwargs), ctx  # type: ignore[arg-type]


def request(
    step: int, n: int = 16, version: str = "sim-v0", probes: bool = True
) -> ProposalRequest:
    """A proposal request."""
    return ProposalRequest(
        request_id=f"r{step}", n=n, policy_version=version, include_eval_probes=probes
    )


def run_steps(
    teacher: BanditTeacher,
    ctx: SimTeacherContext,
    world: SimWorld,
    model: IrtModel,
    steps: int,
    *,
    n: int = 16,
    student: SimulatedStudent | None = None,
    start: int = 0,
) -> list[Proposal]:
    """Propose, roll out, observe and advance ``steps`` times; returns the proposals.

    The model must know the student's current version (``sim-v0`` for a new student).
    """
    student = student or SimulatedStudent(world, StudentConfig(seed=3, curve=TrainingCurve()))
    out: list[Proposal] = []
    for step in range(start, start + steps):
        version = student.policy_version
        prop = teacher.propose(
            request(step, n, version), model, make_rng(0, "test", "propose", str(step))
        )
        specs = [c.spec for c in prop.selected]
        for spec in specs:
            ctx.materialize(spec)
        results: list[RolloutResult] = student.run(specs, 4)
        model.observe(results, {stub_task_id(s): s for s in specs})
        teacher.observe(results, model)
        student.train(results)
        new = student.advance()
        model.advance(new, 10)
        teacher.advance(new, 10, model)
        if prop.eval_probes:
            probe_specs = [c.spec for c in prop.eval_probes]
            for spec in probe_specs:
                ctx.materialize(spec)
            teacher.observe(student.run(probe_specs, 2, is_eval_only=True), model)
        out.append(prop)
    return out
