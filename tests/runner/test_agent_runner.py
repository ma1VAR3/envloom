"""The built-in agent harness (E-13) on the unsafe local sandbox with a fake model server.

A bugfix task is materialized from the minilib fixture; the scripted "solver" restores the clean
sources by copying them from the fixture (possible only because the unsafe sandbox runs on the
host), the "quitter" submits at once. No real model or network is involved.
"""

import json
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import pytest

from envloom.config.models import LLMConfig, LLMProviderConfig, RunnerConfig
from envloom.errors import ConfigError, SandboxInfraError
from envloom.families.base import GateContext
from envloom.families.bugfix import Bugfix
from envloom.families.bugfix.assets import repo_asset_version
from envloom.llm.rollout import build_policy_model
from envloom.materialize.pipeline import materialize_variant
from envloom.runner import RolloutBudget, Runner, RunRequest
from envloom.runner.agent import SUBMIT_COMMAND, AgentRunner, parse_action
from envloom.sandbox.base import SandboxSpec
from envloom.sandbox.local import LocalSession, UnsafeLocalSandbox
from envloom.schemas.events import Event, LLMCostEvent
from envloom.schemas.profile import Pricing, ProfileLimits, TargetProfile
from envloom.schemas.trajectory import Trajectory, is_trajectory_key, trajectory_key
from envloom.schemas.variant import VariantSpec
from tests.fakes import FIXTURES, MINILIB_REPO_ID, FixtureContext, MemoryStorage, minilib_profile
from tests.runner.fake_openai import SUBMIT, FakeOpenAI, bash, fake_openai, turns

SECRET = "sk-test-0123456789-DO-NOT-LEAK"
MINILIB = FIXTURES / "repos" / "minilib"
SOLVE = bash(f"cp -R {MINILIB}/src/. src/ && echo restored", "Restoring the sources.")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[FixtureContext, Path]:
    tmp = tmp_path_factory.mktemp("agent")
    ctx = FixtureContext(
        tmp / "ctx",
        family="bugfix",
        family_config={
            "allow_ungrounded_hidden": True,
            "assets": {"max_candidates_per_function": 2, "qualnames": ["clamp"]},
        },
    )
    ctx.add_repo(minilib_profile(), MINILIB, FIXTURES / "indices" / "minilib")
    family = Bugfix()
    family.build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    bug = next(u for u in ctx.catalog.list_units(status="validated") if u.kind == "bug")
    spec = VariantSpec.create(
        repo_id=MINILIB_REPO_ID,
        repo_asset_version=repo_asset_version(ctx.repo(MINILIB_REPO_ID)),
        family="bugfix",
        family_version=family.version,
        unit_ids=[bug.unit_id],
    )
    out = materialize_variant(family, spec, ctx, tmp / "tasks", check_determinism=False)
    assert out.task.status == "valid", [g for g in out.task.gates if not g.passed]
    return ctx, out.task_dir


class _Bus:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def publish(self, event: Event) -> None:
        self.events.append(event)

    def add_sink(self, sink: object) -> None:
        return

    def flush(self, timeout_s: float | None = None) -> None:
        return

    def close(self) -> None:
        return


def _profile(**limits: Any) -> TargetProfile:
    return TargetProfile(
        profile_id="fake-model@envloom-bash",
        agent="envloom-bash",
        model="fake/model-1",
        provider="fake",
        limits=ProfileLimits(**limits),
        sampling={"temperature": 0.0},
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0),
    )


def _runner(
    ctx: GateContext,
    server: FakeOpenAI,
    *,
    storage: MemoryStorage | None = None,
    bus: _Bus | None = None,
    budget: RolloutBudget | None = None,
    config: RunnerConfig | None = None,
    max_retries: int = 0,
) -> AgentRunner:
    llm = LLMConfig(
        providers={
            "fake": LLMProviderConfig(
                api_key_env="FAKE_PROVIDER_KEY",
                base_url=server.base_url,
                max_retries=max_retries,
            )
        }
    )

    def contexts(family: str) -> AbstractContextManager[GateContext]:
        return nullcontext(ctx)

    return AgentRunner(
        contexts,
        policy_factory=lambda p: build_policy_model(
            llm, p, api_keys={"fake": SECRET}, backoff_s=0.0
        ),
        config=config or RunnerConfig(command_timeout_s=60),
        storage=storage,
        events=bus,
        budget=budget,
    )


def _request(task_dir: Path, profile: TargetProfile, **kw: Any) -> RunRequest:
    return RunRequest(task_dir=task_dir, agent=profile, policy_version="fake-v0", **kw)


def test_parse_action() -> None:
    assert parse_action(bash("ls -la")) == ("ls -la", None)
    assert parse_action("```sh\npwd\n```") == ("pwd", None)
    cmd, err = parse_action("no block here")
    assert cmd is None and err is not None and "exactly one" in err
    cmd, err = parse_action(bash("ls") + bash("pwd"))
    assert cmd is None and err is not None and "2 fenced" in err
    assert parse_action(f"```bash\n{SUBMIT_COMMAND}\n```")[0] == SUBMIT_COMMAND


def test_builtin_oracle_and_nop(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    runner = AgentRunner(lambda family: nullcontext(ctx))
    assert isinstance(runner, Runner)
    (oracle,) = runner.run(RunRequest(task_dir=task_dir, agent="oracle", policy_version="gate"))
    assert oracle.reward == 1.0 and not oracle.infra_error, oracle
    assert all(u.outcome == "solved" for u in oracle.units)
    (nop,) = runner.run(RunRequest(task_dir=task_dir, agent="nop", policy_version="gate"))
    assert nop.reward == 0.0 and not nop.infra_error
    assert nop.usage.cost_usd == 0.0
    assert runner.estimate_cost_usd(RunRequest(task_dir=task_dir, agent="nop", policy_version="x"))
    assert runner.estimate_cost_usd(_request(task_dir, _profile())) is not None


def test_solver_rollout_writes_trajectory_without_secrets(
    built: tuple[FixtureContext, Path],
) -> None:
    ctx, task_dir = built
    storage, bus = MemoryStorage(), _Bus()

    def script(messages: list[dict[str, str]]) -> str:
        return SOLVE if turns(messages) == 0 else SUBMIT

    with fake_openai(script) as server:
        runner = _runner(ctx, server, storage=storage, bus=bus)
        (result,) = runner.run(
            _request(task_dir, _profile(), owner_id="c-test", rollout_ids=["c-test.r0"])
        )
    assert result.reward == 1.0 and not result.infra_error, result
    assert result.units and all(u.outcome == "solved" for u in result.units)
    assert result.usage.steps == 2
    assert result.usage.input_tokens == 2000 and result.usage.output_tokens == 200
    assert result.usage.cost_usd == pytest.approx(2 * (1000 * 1.0 + 100 * 2.0) / 1e6)
    # The key reached the server, sampling params were sent, and the key is stored nowhere.
    assert all(h["authorization"] == f"Bearer {SECRET}" for h in server.headers)
    assert server.requests[0]["model"] == "fake/model-1"
    assert server.requests[0]["temperature"] == 0.0
    assert result.trajectory_ref == trajectory_key("c-test", "c-test.r0")
    assert is_trajectory_key(result.trajectory_ref)
    raw = storage.read_bytes(result.trajectory_ref)
    assert SECRET.encode() not in raw
    traj = Trajectory.model_validate_json(raw)
    assert traj.exit_reason == "submitted" and traj.reward == 1.0
    assert [m.role for m in traj.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert traj.steps[0].command is not None and traj.steps[0].exit_code == 0
    assert "restored" in traj.messages[3].content
    assert traj.usage == result.usage
    costs = [e for e in bus.events if isinstance(e, LLMCostEvent)]
    assert len(costs) == 1
    assert costs[0].payload.role == "rollout" and costs[0].payload.tier == 0
    assert costs[0].payload.cost_usd == result.usage.cost_usd
    assert SECRET not in json.dumps([e.model_dump(mode="json") for e in bus.events])


def test_quitter_scores_zero(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    with fake_openai(lambda messages: SUBMIT) as server:
        server.report_cost = 0.0005  # provider-reported cost wins over the price table
        (result,) = _runner(ctx, server).run(_request(task_dir, _profile()))
    assert result.reward == 0.0 and not result.infra_error
    assert result.units and all(u.outcome == "unsolved" for u in result.units)
    assert result.usage.cost_usd == pytest.approx(0.0005)
    assert result.trajectory_ref is None  # no owner: nothing stored


@pytest.mark.parametrize(
    ("limits", "reply", "reason"),
    [
        ({"max_steps": 2}, bash("ls"), "max_steps"),
        ({}, "I will not use a code block.", "format_errors"),
        ({"max_context_tokens": 600}, bash("ls"), "context_limit"),
    ],
)
def test_agent_limits_are_scored_not_infra(
    built: tuple[FixtureContext, Path], limits: dict[str, int], reply: str, reason: str
) -> None:
    ctx, task_dir = built
    storage = MemoryStorage()
    with fake_openai(lambda messages: reply) as server:
        (result,) = _runner(ctx, server, storage=storage).run(
            _request(task_dir, _profile(**limits), owner_id="s-limits")
        )
    assert not result.infra_error and result.reward == 0.0, result
    assert result.trajectory_ref is not None
    traj = Trajectory.model_validate_json(storage.read_bytes(result.trajectory_ref))
    assert traj.exit_reason == reason


def test_provider_error_is_retried_once(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    calls = {"n": 0}

    def flaky(messages: list[dict[str, str]]) -> str | int:
        calls["n"] += 1
        if calls["n"] == 1:
            return 503
        return SOLVE if turns(messages) == 0 else SUBMIT

    with fake_openai(flaky) as server:
        (result,) = _runner(ctx, server).run(_request(task_dir, _profile()))
    assert result.reward == 1.0 and not result.infra_error


def test_persistent_provider_error_is_infra(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    storage = MemoryStorage()
    with fake_openai(lambda messages: 500) as server:
        (result,) = _runner(ctx, server, storage=storage).run(
            _request(task_dir, _profile(), owner_id="s-x", rollout_ids=["s-x.0"])
        )
        assert len(server.requests) == 2  # first attempt + one retry, no HTTP retries
    assert result.infra_error and result.infra_error_kind == "provider_error"
    assert result.reward is None and result.units == [] and not result.usable_for_learning
    raw = storage.read_bytes("trajectories/s-x/s-x.0.json")
    assert Trajectory.model_validate_json(raw).exit_reason == "infra_error"
    assert SECRET.encode() not in raw


def test_budget_stops_rollout_without_retry(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    budget = RolloutBudget(0.001)
    with fake_openai(lambda messages: bash("ls")) as server:
        server.prompt_tokens = 2000  # $0.002 per call at $1/Mtok: the first call exhausts it
        (result,) = _runner(ctx, server, budget=budget).run(_request(task_dir, _profile()))
        assert len(server.requests) == 1
    assert result.infra_error and result.infra_error_kind == "other"
    assert budget.exhausted and budget.spent_usd == pytest.approx(0.0022)


class _BrokenSandbox(UnsafeLocalSandbox):
    def __init__(self) -> None:
        self.starts = 0

    def start(self, spec: SandboxSpec) -> LocalSession:
        self.starts += 1
        raise SandboxInfraError("sandbox_start", "no capacity")


def test_sandbox_start_failure_is_infra_and_retried(
    built: tuple[FixtureContext, Path], tmp_path: Path
) -> None:
    _, task_dir = built
    broken = _BrokenSandbox()
    other = FixtureContext(tmp_path / "ctx", family="bugfix", sandbox=broken)
    other.add_repo(minilib_profile(), MINILIB, FIXTURES / "indices" / "minilib")
    (result,) = AgentRunner(lambda family: nullcontext(other)).run(
        RunRequest(task_dir=task_dir, agent="nop", policy_version="v")
    )
    assert result.infra_error and result.infra_error_kind == "sandbox_start"
    assert broken.starts == 2


def test_concurrent_attempts_and_missing_policy(built: tuple[FixtureContext, Path]) -> None:
    ctx, task_dir = built
    with fake_openai(lambda messages: SUBMIT) as server:
        runner = _runner(ctx, server, config=RunnerConfig(max_concurrency=2))
        results = runner.run(_request(task_dir, _profile(), n=3, group_id="g1"))
    assert len(results) == 3 and len({r.rollout_id for r in results}) == 3
    assert all(r.group_id == "g1" and r.reward == 0.0 for r in results)
    with pytest.raises(ConfigError, match="policy_factory"):
        AgentRunner(lambda family: nullcontext(ctx)).run(_request(task_dir, _profile()))


def test_missing_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAKE_PROVIDER_KEY", raising=False)
    llm = LLMConfig(providers={"fake": LLMProviderConfig(api_key_env="FAKE_PROVIDER_KEY")})
    with pytest.raises(ConfigError, match="base_url"):
        build_policy_model(llm, _profile())
    model = build_policy_model(
        llm, _profile().model_copy(update={"endpoint": "http://127.0.0.1:9/v1"})
    )
    with pytest.raises(ConfigError, match="FAKE_PROVIDER_KEY"):
        model.chat([], max_tokens=1)
