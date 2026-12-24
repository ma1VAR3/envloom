"""Batch generation on a synthetic workspace with a simulated runner (docs/17 §1, Phase 3 exit)."""

from typing import Any

import pytest

from envloom.calibration import CalibrationPlan, CalibrationResult, TeacherDesign
from envloom.errors import ConfigError
from envloom.schemas.events import PolicyAdvancedEvent
from envloom.schemas.profile import TargetProfile
from envloom.session.generate import GenerateResult, generation_key
from envloom.session.log import iter_session_events
from envloom.sim import (
    SimulatedRunner,
    SimulatedStudent,
    StudentConfig,
    WorldConfig,
    load_world,
)
from tests.session.conftest import WsFactory

WORLD = WorldConfig(seed=21, n_repos=3, units_per_repo=24)
PROFILE = TargetProfile(
    profile_id="sim-1@builtin", agent="envloom-bash", model="sim/student", provider="sim"
)


def _setup(make_ws: WsFactory, cost: float = 0.01) -> tuple[Any, SimulatedStudent]:
    ws = make_ws(world=WORLD)
    student = SimulatedStudent(load_world(ws), StudentConfig(seed=5))
    ws.runner = SimulatedRunner(student, cost_per_rollout_usd=cost)
    return ws, student


def test_generate_returns_n_in_band_tasks_within_budget(make_ws: WsFactory) -> None:
    ws, student = _setup(make_ws)
    job = ws.generate(PROFILE, 8, budget_usd=6.0, rollouts_per_task=4, batch_size=8, force=True)
    result = GenerateResult.model_validate(job.wait(120))
    assert result.status == "completed"
    assert len(result.tasks) == 8 and result.n_confident >= 8
    assert result.cost_usd <= 6.0 and result.rollouts > 0
    lo, hi = result.effective_band
    assert (lo, hi) == pytest.approx((0.15, 0.85))
    for task in result.tasks:
        assert lo <= task.p_ci90[0] and task.p_ci90[1] <= hi
        assert ws.storage.exists(f"{task.ref}/task.toml")
    # The truth agrees: most returned tasks really are near the band.
    specs = {t.task_id: ws.catalog.get_task(t.task_id) for t in result.tasks}
    true_p = [student.pass_probability(task) for task in specs.values()]
    assert sum(lo <= p <= hi for p in true_p) >= 6
    assert ws.storage.exists(generation_key(result.run_id, "result.json"))
    # Every decision of the run replays from its session log.
    report = ws.replay_session(result.session_name)
    assert report.proposals == result.rounds
    # Resuming a finished run proposes nothing new and returns the same tasks.
    again = GenerateResult.model_validate(ws.generate(PROFILE, 8, run_id=result.run_id).wait(60))
    assert [t.task_id for t in again.tasks] == [t.task_id for t in result.tasks]
    assert again.rollouts == result.rollouts


def test_generate_stops_at_the_budget(make_ws: WsFactory) -> None:
    ws, _ = _setup(make_ws, cost=0.05)
    job = ws.generate(PROFILE, 40, budget_usd=1.0, rollouts_per_task=4, batch_size=4, force=True)
    result = GenerateResult.model_validate(job.wait(120))
    assert result.status == "budget_exhausted"
    assert result.cost_usd <= 1.0 + 1e-9
    assert len(result.tasks) <= 40
    with pytest.raises(ConfigError, match="budget"):
        ws.generate(PROFILE, 4)


def test_teacher_design_backs_the_frontier_presets(make_ws: WsFactory) -> None:
    ws, _ = _setup(make_ws)
    raw = ws.calibrate(
        PROFILE, preset="frontier_eval", n_tasks=6, rollouts_per_task=2, budget_usd=1.0, force=True
    ).wait(120)
    result = CalibrationResult.model_validate(raw)
    assert result.status == "completed" and len(result.tasks) == 6
    assert result.theta_mean is not None
    # Generation then starts from the calibrated ability (docs/07 §9).
    gen = GenerateResult.model_validate(
        ws.generate(PROFILE, 2, budget_usd=2.0, rollouts_per_task=2, force=True).wait(120)
    )
    events = list(iter_session_events(ws.storage, gen.session_id))
    first = next(e for e in events if isinstance(e, PolicyAdvancedEvent))
    assert first.payload.metadata["ability_prior"] == [result.theta_mean, result.theta_sd]
    plan = CalibrationPlan(
        run_id=result.run_id,
        profile_id=PROFILE.profile_id,
        policy_version="profile:x",
        preset="frontier_eval",
        n_tasks=4,
        rollouts_per_task=1,
        sizes=[1],
        seed=3,
    )
    assert [s.variant_id for s in TeacherDesign().select(ws, plan)] == [
        s.variant_id for s in TeacherDesign().select(ws, plan)
    ]
    with pytest.raises(ConfigError, match="presets"):
        TeacherDesign().select(ws, plan.model_copy(update={"preset": "anchors"}))


def test_generate_cli_validates_its_options() -> None:
    from typer.testing import CliRunner

    from envloom.cli import app

    out = CliRunner().invoke(app, ["generate", "--help"])
    assert out.exit_code == 0 and "--budget-usd" in out.output
    out = CliRunner().invoke(app, ["generate", "--profile", "p.yaml", "-n", "2", "--goal", "x"])
    assert out.exit_code != 0
