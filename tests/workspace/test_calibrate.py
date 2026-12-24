"""``ws.calibrate``, ``ws.estimate_cost``, ``ws.run_task`` and their CLI on minilib (offline).

The workspace runs on the unsafe local sandbox; the "model" is a fake OpenAI-compatible server on
localhost. Every other conversation is a solver that restores the clean sources from the fork
(possible because the unsafe sandbox runs on the host), the rest submit at once, so calibration
sees mixed outcomes.
"""

import itertools
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from envloom.calibration import CalibrationResult, calibration_key, rollout_id_for
from envloom.cli import app
from envloom.errors import BudgetExceededError, ConfigError
from envloom.schemas.events import Event, LLMCostEvent
from envloom.schemas.profile import Pricing, ProfileLimits, TargetProfile
from envloom.schemas.trajectory import Trajectory
from envloom.workspace import Workspace, WorkspaceCredentials
from tests.runner.fake_openai import SUBMIT, FakeOpenAI, bash, fake_openai, turns

MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"
SECRET = "sk-calibration-SECRET-0123456789"
KEY_VAR = "ENVLOOM_TEST_FAKE_LLM_KEY"


class _Model:
    """Scripted policy: conversations alternate between solving and quitting."""

    def __init__(self) -> None:
        self.fork: Path | None = None
        self._counter = itertools.count()
        self._lock = threading.Lock()
        self.conversations = 0

    def __call__(self, messages: list[dict[str, str]]) -> str:
        if turns(messages) > 0:
            return SUBMIT
        with self._lock:
            k = next(self._counter)
            self.conversations += 1
        if k % 2 == 0 and self.fork is not None:
            return bash(f"cp -R {self.fork}/src/. src/ && echo restored")
        return SUBMIT


def _profile(endpoint: str) -> TargetProfile:
    return TargetProfile(
        profile_id="fake-1@envloom-bash",
        agent="envloom-bash",
        model="fake/model-1",
        provider="fake",
        endpoint=endpoint,
        limits=ProfileLimits(max_steps=10, timeout_s=600),
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0),
    )


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    tmp = tmp_path_factory.mktemp("calibrate")
    model = _Model()
    with fake_openai(model) as server:
        config = {
            "seed": 7,
            "resources": {"local_cache_dir": str(tmp / "cache")},
            "backends": {"sandbox": {"kind": "unsafe_local"}},
            "onboarding": {"flaky_reruns": 2},
            "llm": {
                "providers": {
                    "fake": {
                        "api_key_env": KEY_VAR,
                        "base_url": server.base_url,
                        "max_retries": 0,
                    }
                }
            },
            "runner": {"max_concurrency": 2, "command_timeout_s": 60},
            "families": {
                "bugfix": {
                    "llm": {
                        "grounding_judges": {"enabled": False},
                        "naturalize": {"enabled": False},
                    },
                    "assets": {"max_functions": 4, "max_candidates_per_function": 3},
                    "allow_ungrounded_hidden": True,
                },
                "testwrite": {"enabled": False},
                "reconstruct": {"enabled": False},
            },
        }
        events: list[Event] = []
        ws = Workspace.init(
            tmp / "ws",
            config=config,
            credentials=WorkspaceCredentials(inference_api_keys={"fake": SECRET}),
        )
        ws.subscribe(events.append)
        onboard = ws.onboard([str(MINILIB)], visibility="public").wait()
        assert isinstance(onboard, dict) and onboard["failed"] == {}
        repo_ids = onboard["repo_ids"]
        assert isinstance(repo_ids, list)
        repo_id = str(repo_ids[0])
        ws.accept([repo_id])
        ws.build_assets(["bugfix"]).wait()
        model.fork = ws.storage.materialize(f"repos/{repo_id}/fork")
        yield ws, server, model, events, tmp
        ws.close()


def _calibrate(ws: Workspace, server: FakeOpenAI, **kw: Any) -> CalibrationResult:
    args: dict[str, Any] = {
        "n_tasks": 4,
        "rollouts_per_task": 2,
        "sizes": [1, 2],
        "families": ["bugfix"],
        "budget_usd": 20.0,
    }
    args.update(kw)
    raw = ws.calibrate(_profile(server.base_url), **args).wait()
    return CalibrationResult.model_validate(raw)


def test_calibrate_end_to_end(setup: Any) -> None:
    ws, server, _, events, _ = setup
    before = len(server.requests)
    result = _calibrate(ws, server)
    assert result.status == "completed"
    # Four anchors, three tasks: bugfix drops a masked unit from one 2-unit anchor, which then
    # builds the same task as a 1-unit anchor and is skipped (docs/04 §2).
    assert len(result.tasks) == 3 and result.n_rollouts == 6 and result.n_infra_errors == 0
    assert [v for v, why in result.skipped.items() if why.startswith("same task as")]
    assert {t.family for t in result.tasks} == {"bugfix"}
    assert sorted({t.n_units for t in result.tasks}) == [1, 2]
    rewards = [t.mean_reward for t in result.tasks]
    assert any(r and r > 0 for r in rewards) and any(r is not None and r < 1 for r in rewards)
    assert result.theta_mean is not None and result.theta_sd is not None and result.theta_sd > 0
    assert result.cost_usd > 0
    # The ability is stored and found by profile.
    latest = ws.calibrated_ability("fake-1@envloom-bash")
    assert latest is not None and latest.run_id == result.run_id
    assert latest.prior() == (result.theta_mean, result.theta_sd)
    assert ws.storage.exists(calibration_key(result.run_id, "plan.json"))
    assert result.model_state_key is not None and ws.storage.exists(result.model_state_key)
    # Results are in the catalog with stored, secret-free trajectories.
    rollouts = [
        r
        for r in ws.catalog.list_rollouts(policy_version="profile:fake-1@envloom-bash")
        if r.rollout_id.startswith(result.run_id)
    ]
    assert len(rollouts) == 6
    for r in rollouts:
        assert r.trajectory_ref == f"trajectories/{result.run_id}/{r.rollout_id}.json"
        raw = ws.storage.read_bytes(r.trajectory_ref)
        assert SECRET.encode() not in raw
        assert Trajectory.model_validate_json(raw).owner_id == result.run_id
    assert all(h["authorization"] == f"Bearer {SECRET}" for h in server.headers[before:])
    ws.events.flush()
    costs = [
        e
        for e in events
        if isinstance(e, LLMCostEvent) and e.payload.cache_key.startswith(result.run_id)
    ]
    assert len(costs) == 6 and all(e.payload.role == "rollout" for e in costs)
    assert SECRET not in json.dumps([e.model_dump(mode="json") for e in events])
    # Resuming the same run makes no new model calls.
    calls = len(server.requests)
    again = _calibrate(ws, server, run_id=result.run_id)
    assert len(server.requests) == calls
    assert again.n_rollouts == 6 and again.theta_mean == pytest.approx(result.theta_mean)
    first = result.tasks[0]
    assert rollout_id_for(result.run_id, first.task_id, 0) in {r.rollout_id for r in rollouts}


def test_calibrate_budget_checks(setup: Any) -> None:
    ws, server, *_ = setup
    # A profile without measured rollouts: the packaged (pessimistic) assumptions apply.
    profile = _profile(server.base_url).model_copy(update={"profile_id": "fresh@envloom-bash"})
    with pytest.raises(BudgetExceededError):
        ws.calibrate(profile, n_tasks=3, rollouts_per_task=2, budget_usd=1.0)
    with pytest.raises(ConfigError, match="budget"):
        ws.calibrate(profile, n_tasks=1)
    unpriced = profile.model_copy(update={"pricing": Pricing(), "model": "fake/unpriced"})
    with pytest.raises(BudgetExceededError, match="unknown prices"):
        ws.calibrate(unpriced, n_tasks=1, budget_usd=100.0)


def test_calibrate_stops_between_waves_when_budget_runs_out(setup: Any) -> None:
    ws, server, *_ = setup
    server.report_cost = 2.0  # every model call reports $2
    try:
        result = _calibrate(ws, server, rollouts_per_task=1, budget_usd=5.0, force=True)
    finally:
        server.report_cost = None
    assert result.status == "budget_exhausted"
    assert result.n_rollouts == 2 and len(result.tasks) == 2
    assert result.cost_usd >= 4.0


def test_estimate_cost_uses_measurements(setup: Any) -> None:
    ws, server, *_ = setup
    profile = _profile(server.base_url)
    est = ws.estimate_cost("calibrate", profile=profile, n_tasks=10, rollouts_per_task=2)
    assert est.plan == "calibrate"
    rollouts = next(ln for ln in est.lines if ln.category == "rollouts")
    # 6 + 2 rollouts of the earlier tests replace the token assumptions.
    assert "measured, n=8" in rollouts.note
    mat = next(ln for ln in est.lines if ln.category == "materialize")
    assert mat.quantity == 10 and mat.container_s_high
    assert est.wall_hours_high > 0 and est.container_hours_high >= est.wall_hours_high
    session = ws.estimate_cost("session", n_tasks=50)
    assert [ln.category for ln in session.lines] == ["materialize"]
    assert ws.estimate_cost("session", profile=profile, n_tasks=5).lines[1].quantity == 5 * 8


def test_run_task_and_cli(setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, server, _, _, tmp = setup
    task_id = ws.calibrations()[0].tasks[0].task_id
    (oracle,) = ws.run_task(task_id, "oracle")
    assert oracle.reward == 1.0 and oracle.trajectory_ref is not None
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(yaml.safe_dump(_profile(server.base_url).model_dump(mode="json")))
    cli = CliRunner()
    location = str(tmp / "ws")
    # A separate CLI process-like call opens the workspace without credentials: the key comes
    # from the environment variable named in config.
    monkeypatch.setenv(KEY_VAR, SECRET)
    out = cli.invoke(app, ["tasks", "run", task_id, "--profile", str(profile_file), "-w", location])
    assert out.exit_code == 0, out.output
    assert json.loads(out.output.splitlines()[-1])["task_id"] == task_id
    out = cli.invoke(
        app,
        [
            "calibrate",
            "--profile",
            str(profile_file),
            "--tasks",
            "1",
            "--rollouts",
            "1",
            "--budget-usd",
            "5",
            "--family",
            "bugfix",
            "-w",
            location,
        ],
    )
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout)["status"] == "completed"
    out = cli.invoke(app, ["calibrations", "-w", location, "--profile-id", "fake-1@envloom-bash"])
    assert out.exit_code == 0 and len(out.output.strip().splitlines()) >= 2
    out = cli.invoke(
        app,
        [
            "cost",
            "estimate",
            "--plan",
            "calibrate",
            "--profile",
            str(profile_file),
            "-w",
            location,
            "--json",
        ],
    )
    assert out.exit_code == 0, out.output
    assert json.loads(out.output)["plan"] == "calibrate"
    out = cli.invoke(app, ["calibrate", "--profile", str(profile_file), "-w", location])
    assert out.exit_code == 2 and "budget" in out.output
