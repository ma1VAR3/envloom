"""Tests for HarborRunner: command construction, result parsing, and a docker smoke run (S1)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from envloom.errors import SandboxError
from envloom.ids import make_task_id
from envloom.runner import Runner, RunRequest
from envloom.runner.harbor import (
    ENV_FILE_VAR,
    HarborRunner,
    classify_harbor_exception,
    parse_trial,
)
from envloom.schemas.profile import Pricing, TargetProfile

SMOKE = Path(__file__).parents[1] / "fixtures" / "harbor" / "smoke"


def _profile(**kw: object) -> TargetProfile:
    data: dict[str, object] = {
        "profile_id": "p1",
        "agent": "mini-swe-agent",
        "model": "qwen/qwen3-coder",
        "provider": "openrouter",
    }
    data.update(kw)
    return TargetProfile.model_validate(data)


def test_builtin_agent_command(tmp_path: Path) -> None:
    runner = HarborRunner(tmp_path / "jobs")
    assert isinstance(runner, Runner)
    args = runner.build_command(
        RunRequest(task_dir=SMOKE, agent="oracle", n=2, policy_version="gate"), "job1"
    )
    assert args[:5] == ["uvx", "--from", "harbor==0.27.0", "harbor", "run"]
    assert args[args.index("--agent") + 1] == "oracle"
    assert args[args.index("--n-attempts") + 1] == "2"
    assert args[args.index("--job-name") + 1] == "job1"
    assert args[args.index("--env") + 1] == "docker"
    assert "--model" not in args and "--env-file" not in args


def test_profile_agent_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_FILE_VAR, str(tmp_path / "keys.env"))
    runner = HarborRunner(tmp_path / "jobs")
    req = RunRequest(
        task_dir=SMOKE,
        agent=_profile(endpoint="http://localhost:8000/v1"),
        policy_version="step-0",
        timeout_s=600,
    )
    args = runner.build_command(req, "j")
    assert args[args.index("--agent") + 1] == "mini-swe-agent"
    assert args[args.index("--model") + 1] == "openrouter/qwen/qwen3-coder"
    assert args[args.index("--base-url") + 1] == "http://localhost:8000/v1"
    assert args[args.index("--env-file") + 1] == str(tmp_path / "keys.env")
    # task agent timeout is 300 s; 600 s requested -> multiplier 2
    assert args[args.index("--agent-timeout-multiplier") + 1] == "2"
    slug = runner.build_command(
        req.model_copy(update={"agent": _profile(model="openrouter/x/y")}), "j"
    )
    assert slug[slug.index("--model") + 1] == "openrouter/x/y"


def test_cost_estimates(tmp_path: Path) -> None:
    runner = HarborRunner(tmp_path)
    builtin = RunRequest(task_dir=SMOKE, agent="nop", policy_version="g")
    assert runner.estimate_cost_usd(builtin) == (0.0, 0.0)
    unpriced = builtin.model_copy(update={"agent": _profile()})
    assert runner.estimate_cost_usd(unpriced) is None
    priced = builtin.model_copy(
        update={"agent": _profile(pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0)), "n": 2}
    )
    low, high = runner.estimate_cost_usd(priced) or (0.0, 0.0)
    assert 0 < low < high


def _trial(
    root: Path, name: str, result: dict[str, object], units: dict[str, object] | None
) -> Path:
    trial = root / name
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps(result))
    if units is not None:
        (trial / "verifier" / "units.json").write_text(json.dumps(units))
    return trial


_UNITS: dict[str, object] = {
    "reward_mode": "binary",
    "reward": 1.0,
    "units": [{"unit_id": "u-1", "outcome": "solved"}],
    "regressions": {"count": 0, "tests": []},
}


def test_parse_trial_variants(tmp_path: Path) -> None:
    req = RunRequest(task_dir=SMOKE, agent="oracle", policy_version="gate")
    base: dict[str, object] = {
        "started_at": "2026-12-01T02:00:48Z",
        "finished_at": "2026-12-01T02:01:22Z",
        "agent_result": {"n_input_tokens": 10, "n_output_tokens": 2, "cost_usd": 0.0},
        "verifier_result": {"rewards": {"reward": 1.0}},
        "exception_info": None,
    }
    tid = "t-0123456789abcdef"
    ok = parse_trial(_trial(tmp_path / "j", "a", base, _UNITS), task_id=tid, request=req)
    assert ok.reward == 1.0 and not ok.infra_error and ok.units[0].outcome == "solved"
    assert ok.usage.wall_s == 34.0 and ok.usage.input_tokens == 10
    assert ok.rollout_id == "j/a"

    no_units = parse_trial(_trial(tmp_path / "j", "b", base, None), task_id=tid, request=req)
    assert no_units.reward == 1.0 and no_units.units == []

    crashed = dict(base, exception_info={"exception_type": "DockerBuildError"})
    bad = parse_trial(_trial(tmp_path / "j", "c", crashed, None), task_id=tid, request=req)
    assert bad.infra_error and bad.reward is None
    assert bad.infra_error_kind == "image_build"

    timeout = dict(base, exception_info={"exception_type": "AgentTimeoutError"})
    slow = parse_trial(_trial(tmp_path / "j", "d", timeout, _UNITS), task_id=tid, request=req)
    assert not slow.infra_error and slow.reward == 1.0  # agent faults are scored

    empty = dict(base, verifier_result=None)
    none = parse_trial(_trial(tmp_path / "j", "e", empty, None), task_id=tid, request=req)
    assert none.infra_error_kind == "missing_output"

    infra_units = dict(_UNITS, infra_error=True, infra_error_kind="verifier_timeout")
    inf = parse_trial(_trial(tmp_path / "j", "f", base, infra_units), task_id=tid, request=req)
    assert inf.infra_error_kind == "verifier_timeout"

    broken = parse_trial(
        _trial(tmp_path / "j", "g", base, {"nonsense": 1}), task_id=tid, request=req
    )
    assert broken.infra_error_kind == "verifier_crash"


def test_run_retries_infra_errors_once(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    calls: list[list[str]] = []

    def fake_exec(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        job = jobs / args[args.index("--job-name") + 1]
        n = int(args[args.index("--n-attempts") + 1])
        for i in range(n):
            exc = (
                {"exception_type": "EnvironmentStartTimeoutError"}
                if len(calls) == 1 and i == 0
                else None
            )
            _trial(job, f"t{i}", {"exception_info": exc}, _UNITS)
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = HarborRunner(jobs, exec_fn=fake_exec)
    results = runner.run(RunRequest(task_dir=SMOKE, agent="oracle", n=2, policy_version="g"))
    assert len(calls) == 2 and calls[1][calls[1].index("--n-attempts") + 1] == "1"
    assert len(results) == 2 and not any(r.infra_error for r in results)
    assert all(r.task_id == make_task_id(SMOKE) for r in results)


def test_run_without_job_dir_raises(tmp_path: Path) -> None:
    def fake_exec(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 2, "", "bad flag")

    runner = HarborRunner(tmp_path, exec_fn=fake_exec)
    with pytest.raises(SandboxError, match="bad flag"):
        runner.run(RunRequest(task_dir=SMOKE, agent="nop", policy_version="g"))


@pytest.mark.docker
@pytest.mark.parametrize(("agent", "expected"), [("oracle", 1.0), ("nop", 0.0)])
def test_harbor_smoke(tmp_path: Path, agent: str, expected: float) -> None:
    """Roadmap Phase 1 first task (S1): oracle -> 1, nop -> 0, separate no-network verifier."""
    if shutil.which("uvx") is None or shutil.which("docker") is None:
        pytest.skip("uvx/docker not available")
    task = tmp_path / "smoke"
    shutil.copytree(SMOKE, task)
    runner = HarborRunner(tmp_path / "jobs")
    request = RunRequest.model_validate(
        {"task_dir": task, "agent": agent, "policy_version": "gate"}
    )
    [result] = runner.run(request)
    assert not result.infra_error, result.infra_error_kind
    assert result.reward == expected
    assert len(result.units) == 2
    assert all(u.outcome == ("solved" if expected else "unsolved") for u in result.units)


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        ("VerifierTimeoutError", "verifier_timeout"),
        ("VerifierOutputParseError", "verifier_crash"),
        ("RewardFileNotFoundError", "missing_output"),
        ("ImagePullError", "image_pull"),
        ("DockerBuildError", "image_build"),
        ("EnvironmentStartTimeoutError", "sandbox_start"),
        ("OutOfMemoryError", "resource_exhausted"),
        ("ConnectionResetError", "network"),
        ("RateLimitError", "provider_error"),
        ("ContainerDiedError", "sandbox_lost"),
        ("ValueError", "other"),
    ],
)
def test_classify_harbor_exception(exc: str, kind: str) -> None:
    assert classify_harbor_exception(exc) == kind
