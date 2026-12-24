"""Phase 3 exit on a synthetic workspace (docs/14): a full online session driven by envloom's own
runner (a simulated student behind ``SimulatedRunner``), with the real bandit teacher, holdout
probes, a crash and resume in another process-like workspace object, and replay of every decision.
The same loop with uniform sampling is the baseline for the zero-variance share."""

import time
from pathlib import Path
from typing import Any

from envloom.config.models import TeacherConfig
from envloom.schemas.profile import TargetProfile
from envloom.schemas.session import SessionStatus
from envloom.session.core import OnlineSession
from envloom.session.driver import run_batch, run_probes
from envloom.sim import (
    SimulatedRunner,
    SimulatedStudent,
    StudentConfig,
    TrainingCurve,
    UniformTeacher,
    WorldConfig,
    load_world,
)
from envloom.teacher import BanditTeacher, TeacherContext
from envloom.workspace import Workspace
from tests.session.conftest import WsFactory, ws_config

WORLD = WorldConfig(seed=31, n_repos=6, units_per_repo=30)
PROFILE = TargetProfile(profile_id="sim@exit", agent="envloom-bash", model="sim", provider="sim")
CONFIG: dict[str, Any] = {
    "teacher": {
        "prefetch": {"per_repo": 0, "max_wait_s": 30.0},
        "group_size": 8,
        "holdout": {"every_steps": 3, "probes": 4},
    },
    "session": {"lease_ttl_s": 0.3, "snapshot_every": 40},
}
STEPS = 20
BATCH = 8


def _uniform(ctx: TeacherContext, cfg: TeacherConfig, seed: int) -> UniformTeacher:
    return UniformTeacher(ctx, cfg)


def _student(ws: Workspace) -> SimulatedStudent:
    curve = TrainingCurve(theta0=-0.5, gain=2.0, scale=40.0, transfer=0.5)
    return SimulatedStudent(load_world(ws), StudentConfig(seed=7, curve=curve))


def _steps(
    sess: OnlineSession, student: SimulatedStudent, runner: SimulatedRunner, steps: int
) -> None:
    """Trainer loop: batch through the runner, train, probe when due, advance."""
    for _ in range(steps):
        driven = run_batch(sess, runner, PROFILE, BATCH)
        assert driven.batch.status == "full"
        student.train(driven.results)
        run_probes(sess, runner, PROFILE, sess.policy_version)
        sess.advance(student.advance(), train_steps=1)


def _workspace(make_ws: WsFactory, name: str) -> Workspace:
    ws = make_ws(name, world=WORLD)
    ws.set_holdout([sorted(r.repo_id for r in ws.catalog.list_repos())[-1]])
    return ws


def test_online_session_end_to_end_with_crash_resume_and_replay(make_ws: WsFactory) -> None:
    started = time.perf_counter()
    ws = _workspace(make_ws, "bandit")
    student = _student(ws)
    runner = SimulatedRunner(student, cost_per_rollout_usd=0.001)
    sess = ws.session("train", config=CONFIG, policy_version=student.policy_version, seed=5)
    assert isinstance(sess.engine.teacher, BanditTeacher)
    _steps(sess, student, runner, STEPS // 2)
    sess.task_source().next_batch(BATCH)  # delivered, then the process "dies" before reporting
    sess._lease.stop(release=False)
    sess.prefetcher.close()

    other = Workspace.open(ws.location, overrides=ws_config(Path(ws.location).parent))
    try:
        time.sleep(0.4)  # the dead owner's lease expires
        resumed = other.session("train")
        assert resumed.session_id == sess.session_id
        assert resumed.status().counts.proposals == STEPS // 2 + 1
        _steps(resumed, student, runner, STEPS - STEPS // 2)
        status: SessionStatus = resumed.status()
        resumed.close()
        report = other.replay_session("train")
        assert report.state_digest == resumed.engine.state_digest()
    finally:
        other.close()
    counts = status.counts
    assert counts.proposals == STEPS + 1 and counts.rollouts >= STEPS * BATCH * 8
    assert counts.eval_only > 0 and status.holdout.probes_delivered > 0
    assert status.coverage.repos_used == 5  # never the holdout repo
    assert counts.cost_usd > 0 and status.budgets.exhausted is None
    assert status.teacher is not None and status.teacher["holdout_gap"] is not None
    zero = status.groups.zero_variance_share
    assert zero is not None
    # Uniform sampling at the same budget is the baseline (docs/13 E1).
    ws_u = _workspace(make_ws, "uniform")
    student_u = _student(ws_u)
    runner_u = SimulatedRunner(student_u)
    with ws_u.session(
        "train", config=CONFIG, policy_version=student_u.policy_version, teacher=_uniform, seed=5
    ) as uni:
        _steps(uni, student_u, runner_u, STEPS)
        zero_u = uni.status().groups.zero_variance_share
    assert zero_u is not None
    assert zero <= 0.7 * zero_u, (zero, zero_u)
    assert time.perf_counter() - started < 60
