"""The built-in agent harness in real containers (``HarborSandbox``, local Docker).

Opt-in (``pytest -m docker``). The repo base image is stood in for by an image built from the
fixture (clean fork with hidden tests removed, plus pytest), as in the bugfix Harbor test. The
scripted model writes the clean ``mathutil.py`` with a heredoc, so it solves the task inside the
container; ``nop`` and ``oracle`` check both ends; one command checks the agent has no network.
"""

import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from envloom.config.models import LLMConfig, LLMProviderConfig, RunnerConfig
from envloom.families.bugfix import Bugfix
from envloom.families.bugfix.assets import repo_asset_version
from envloom.llm.rollout import build_policy_model
from envloom.materialize.overlay import emulate_base_tree
from envloom.materialize.pipeline import materialize_variant
from envloom.runner import RunRequest
from envloom.runner.agent import AgentRunner
from envloom.sandbox.base import ImageRef
from envloom.sandbox.harbor import HarborSandbox
from envloom.schemas.profile import Pricing, TargetProfile
from envloom.schemas.trajectory import Trajectory
from envloom.schemas.variant import VariantSpec
from tests.fakes import FIXTURES, MINILIB_REPO_ID, FixtureContext, MemoryStorage, minilib_profile
from tests.runner.fake_openai import SUBMIT, bash, fake_openai, turns

pytestmark = pytest.mark.docker

BASE_TAG = "envloom-test/minilib-base:agent-it"
MINILIB = FIXTURES / "repos" / "minilib"


def _run(cmd: list[str], timeout: float = 900.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


class _DockerContext(FixtureContext):
    def repo_image(self, repo_id: str) -> ImageRef:
        return ImageRef(tag=BASE_TAG)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[_DockerContext, Path]:
    if shutil.which("docker") is None or _run(["docker", "info"], 60).returncode != 0:
        pytest.skip("docker is not available")
    tmp = tmp_path_factory.mktemp("agent-docker")
    ctx = _DockerContext(
        tmp / "ctx",
        family="bugfix",
        family_config={
            "allow_ungrounded_hidden": True,
            "assets": {"max_candidates_per_function": 2, "qualnames": ["clamp"]},
        },
        sandbox=HarborSandbox(),
    )
    ctx.add_repo(minilib_profile(), MINILIB, FIXTURES / "indices" / "minilib")
    context = tmp / "basebuild"
    emulate_base_tree(ctx, MINILIB_REPO_ID, context / "app")
    (context / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir pytest==8.4.1\n"
        "COPY app/ /app/\n"
        "WORKDIR /app\n"
    )
    done = _run(["docker", "build", "-q", "-t", BASE_TAG, str(context)])
    assert done.returncode == 0, done.stderr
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


def test_builtin_agents_in_docker(built: tuple[_DockerContext, Path]) -> None:
    ctx, task_dir = built
    runner = AgentRunner(lambda family: nullcontext(ctx))
    (oracle,) = runner.run(RunRequest(task_dir=task_dir, agent="oracle", policy_version="gate"))
    assert oracle.reward == 1.0 and not oracle.infra_error, oracle
    (nop,) = runner.run(RunRequest(task_dir=task_dir, agent="nop", policy_version="gate"))
    assert nop.reward == 0.0 and not nop.infra_error, nop


def test_scripted_model_solves_in_docker(built: tuple[_DockerContext, Path]) -> None:
    ctx, task_dir = built
    clean = (MINILIB / "src" / "minilib" / "mathutil.py").read_text()
    write = f"cat > src/minilib/mathutil.py <<'ENVLOOM_EOF'\n{clean}ENVLOOM_EOF"
    probe = (
        "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)\" "
        "&& echo ONLINE || echo OFFLINE"
    )
    script = [bash(probe), bash(write), bash("python -m pytest -q tests 2>&1 | tail -3"), SUBMIT]

    def reply(messages: list[dict[str, str]]) -> str:
        return script[min(turns(messages), len(script) - 1)]

    storage = MemoryStorage()
    profile = TargetProfile(
        profile_id="fake@docker",
        agent="envloom-bash",
        model="fake/model",
        provider="fake",
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=1.0),
    )
    with fake_openai(reply) as server:
        llm = LLMConfig(
            providers={"fake": LLMProviderConfig(api_key_env="", base_url=server.base_url)}
        )
        runner = AgentRunner(
            lambda family: nullcontext(ctx),
            policy_factory=lambda p: build_policy_model(llm, p),
            config=RunnerConfig(command_timeout_s=120),
            storage=storage,
        )
        (result,) = runner.run(
            RunRequest(task_dir=task_dir, agent=profile, policy_version="v0", owner_id="docker")
        )
    assert result.reward == 1.0 and not result.infra_error, result
    assert result.trajectory_ref is not None
    traj = Trajectory.model_validate_json(storage.read_bytes(result.trajectory_ref))
    assert traj.exit_reason == "submitted" and len(traj.steps) == 4
    assert "OFFLINE" in traj.messages[3].content  # the agent sandbox has no network
    assert traj.steps[2].exit_code == 0
