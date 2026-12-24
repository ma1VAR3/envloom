"""Phase 3 exit on a real repository (docs/14): minilib, the unsafe local sandbox, envloom's
built-in agent runner talking to a fake OpenAI-compatible server on localhost, and the bandit
teacher.

* A full online session in which the runner acts as the trainer: batches, rollouts with stored
  trajectories and reported costs, advances, holdout probes, a crash and a resume from storage in
  another workspace object, and replay of every decision.
* Batch generation for the fixed fake profile within a budget.
"""

import itertools
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from envloom.schemas.profile import Pricing, ProfileLimits, TargetProfile
from envloom.schemas.trajectory import Trajectory, is_trajectory_key
from envloom.session.driver import run_batch, run_probes
from envloom.session.generate import GenerateResult
from envloom.teacher import BanditTeacher
from envloom.workspace import Workspace, WorkspaceCredentials
from tests.runner.fake_openai import SUBMIT, FakeOpenAI, bash, fake_openai, turns

# ~30 s (onboarding + a bugfix build on minilib): kept out of the default run, see AGENTS.md §7.
pytestmark = pytest.mark.slow

MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"
SECRET = "sk-exit-SECRET-0123456789"
KEY_VAR = "ENVLOOM_TEST_EXIT_LLM_KEY"
SESSION: dict[str, Any] = {
    "teacher": {
        "prefetch": {"per_repo": 0, "max_wait_s": 300.0},
        "group_size": 2,
        "holdout": {"every_steps": 1, "probes": 1},
    },
    "session": {"lease_ttl_s": 0.5},
}


class _Model:
    """Scripted policy: every other conversation restores the clean sources, the rest quit."""

    def __init__(self) -> None:
        self.fork: Path | None = None
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def __call__(self, messages: list[dict[str, str]]) -> str:
        if turns(messages) > 0:
            return SUBMIT
        with self._lock:
            k = next(self._counter)
        if k % 2 == 0 and self.fork is not None:
            return bash(f"cp -R {self.fork}/src/. src/ && echo restored")
        return SUBMIT


def _profile(endpoint: str) -> TargetProfile:
    return TargetProfile(
        profile_id="fake-exit@envloom-bash",
        agent="envloom-bash",
        model="fake/model-exit",
        provider="fake",
        endpoint=endpoint,
        limits=ProfileLimits(max_steps=4, timeout_s=300),
        pricing=Pricing(input_per_mtok=0.1, output_per_mtok=0.2),
    )


def _config(tmp: Path, server: FakeOpenAI) -> dict[str, Any]:
    return {
        "seed": 11,
        "resources": {"local_cache_dir": str(tmp / "cache")},
        "backends": {"sandbox": {"kind": "unsafe_local"}, "sinks": []},
        "onboarding": {"flaky_reruns": 2},
        "llm": {
            "providers": {
                "fake": {"api_key_env": KEY_VAR, "base_url": server.base_url, "max_retries": 0}
            }
        },
        "runner": {"max_concurrency": 2, "command_timeout_s": 60},
        "families": {
            "bugfix": {
                "llm": {"grounding_judges": {"enabled": False}, "naturalize": {"enabled": False}},
                "assets": {"max_functions": 4, "max_candidates_per_function": 3},
                "allow_ungrounded_hidden": True,
            },
            "testwrite": {"enabled": False},
            "reconstruct": {"enabled": False},
        },
    }


@pytest.fixture(scope="module")
def minilib_ws(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    tmp = tmp_path_factory.mktemp("exit")
    model = _Model()
    with fake_openai(model) as server:
        creds = WorkspaceCredentials(inference_api_keys={"fake": SECRET})
        ws = Workspace.init(tmp / "ws", config=_config(tmp, server), credentials=creds)
        onboard = ws.onboard([str(MINILIB)], visibility="public").wait()
        assert isinstance(onboard, dict) and onboard["failed"] == {}
        repo_ids = onboard["repo_ids"]
        assert isinstance(repo_ids, list)
        ws.accept([str(repo_ids[0])])
        ws.build_assets(["bugfix"]).wait()
        model.fork = ws.storage.materialize(f"repos/{repo_ids[0]}/fork")
        yield ws, server, creds, tmp
        ws.close()


def test_online_session_with_our_runner_as_the_trainer(minilib_ws: Any) -> None:
    ws, server, creds, _tmp = minilib_ws
    profile = _profile(server.base_url)
    runner = ws.rollout_runner()
    sess = ws.session("exit", config=SESSION, policy_version="step-0")
    assert isinstance(sess.engine.teacher, BanditTeacher)
    results = []
    for step in range(1, 3):
        driven = run_batch(sess, runner, profile, 2)
        assert driven.batch and driven.results
        results.extend(driven.results)
        results.extend(run_probes(sess, runner, profile, sess.policy_version))
        sess.advance(f"step-{step}", train_steps=10)
    sess.task_source().next_batch(2)  # delivered, then the process "dies" before reporting
    sess._lease.stop(release=False)
    sess.prefetcher.close()

    other = Workspace.open(ws.location, credentials=creds)
    try:
        time.sleep(0.6)  # the dead owner's lease expires
        resumed = other.session("exit")
        assert resumed.session_id == sess.session_id and resumed.policy_version == "step-2"
        driven = run_batch(resumed, other.rollout_runner(), profile, 2)
        results.extend(driven.results)
        resumed.advance("step-3", train_steps=10)
        status = resumed.status()
        resumed.close()
        assert other.replay_session("exit").state_digest == resumed.engine.state_digest()
    finally:
        other.close()
    counts = status.counts
    assert counts.proposals == 4 and counts.rollouts == len(results) and counts.infra_errors == 0
    assert counts.cost_usd > 0 and counts.policy_versions == 4
    rewards = {r.reward for r in results}
    assert rewards == {0.0, 1.0}, "the scripted policy solves some tasks and fails others"
    assert status.holdout.probes_delivered > 0 and counts.eval_only > 0
    for r in results:
        assert r.trajectory_ref is not None and is_trajectory_key(r.trajectory_ref)
        assert r.trajectory_ref.startswith(f"trajectories/{sess.session_id}/")
        assert Trajectory.model_validate_json(ws.storage.read_bytes(r.trajectory_ref))
    stored = ws.catalog.list_rollouts(policy_version="step-1")
    assert {r.rollout_id for r in stored} <= {r.rollout_id for r in results}


def test_generate_for_the_fake_profile_within_budget(minilib_ws: Any) -> None:
    ws, server, _, _ = minilib_ws
    profile = _profile(server.base_url)
    job = ws.generate(
        profile,
        1,
        band=(0.3, 0.7),
        margin=0.0,
        budget_usd=5.0,
        rollouts_per_task=2,
        batch_size=2,
        max_rounds=3,
    )
    result = GenerateResult.model_validate(job.wait(600))
    assert result.status in ("completed", "max_rounds")
    assert result.cost_usd <= 5.0 and result.rollouts > 0
    for task in result.tasks:
        assert task.p_ci90[0] >= 0.3 and task.p_ci90[1] <= 0.7
    assert ws.replay_session(result.session_name).proposals == result.rounds
