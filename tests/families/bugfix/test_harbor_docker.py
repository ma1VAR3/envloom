"""Exit criterion: real Harbor 0.27.0 ``oracle`` and ``nop`` runs on a materialized minilib task.

Opt-in (``pytest -m docker``): needs Docker and ``uvx``; uses only Harbor's free built-in agents.
The repo base image that onboarding will provide is stood in for by an image built here from the
fixture (clean fork with hidden tests removed, plus pytest).
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import JsonValue

from envloom.families.bugfix import Bugfix
from envloom.families.bugfix.assets import repo_asset_version
from envloom.materialize.overlay import emulate_base_tree
from envloom.materialize.pipeline import materialize_variant
from envloom.sandbox.base import ImageRef
from envloom.schemas.variant import VariantSpec
from tests.fakes import FIXTURES, MINILIB_REPO_ID, FixtureContext, minilib_context, minilib_profile

pytestmark = pytest.mark.docker

BASE_TAG = "envloom-test/minilib-base:harbor-it"
HARBOR = ["uvx", "--from", "harbor==0.27.0", "harbor"]


def _run(cmd: list[str], timeout: float = 900.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


@pytest.fixture(scope="module")
def base_image(tmp_path_factory: pytest.TempPathFactory) -> str:
    if shutil.which("docker") is None or _run(["docker", "info"], 60).returncode != 0:
        pytest.skip("docker is not available")
    if shutil.which("uvx") is None:
        pytest.skip("uvx is not available")
    ctx = minilib_context(tmp_path_factory.mktemp("basectx"))
    context = tmp_path_factory.mktemp("basebuild")
    emulate_base_tree(ctx, MINILIB_REPO_ID, context / "app")
    (context / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir pytest==8.4.1 pytest-timeout==2.4.0\n"
        "COPY app/ /app/\n"
        "WORKDIR /app\n"
    )
    built = _run(["docker", "build", "-q", "-t", BASE_TAG, str(context)])
    assert built.returncode == 0, built.stderr
    return BASE_TAG


class _HarborContext(FixtureContext):
    def repo_image(self, repo_id: str) -> ImageRef:
        return ImageRef(tag=BASE_TAG)


def _harbor(task: Path, agent: str, jobs: Path) -> dict[str, object]:
    proc = _run([*HARBOR, "run", "-p", str(task), "-a", agent, "-o", str(jobs), "-y", "-q"])
    files = sorted(jobs.rglob("verifier/units.json"))
    assert files, f"no units.json for {agent}:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    data = json.loads(files[-1].read_text())
    assert isinstance(data, dict)
    reward = json.loads(files[-1].with_name("reward.json").read_text())
    data["_reward_json"] = reward
    return data


def test_harbor_oracle_and_nop(base_image: str, tmp_path: Path) -> None:
    config: dict[str, JsonValue] = {
        "allow_ungrounded_hidden": True,
        "assets": {
            "max_candidates_per_function": 2,
            "qualnames": ["clamp", "truncate", "BoundedStack.pop"],
        },
    }
    ctx = _HarborContext(tmp_path / "ctx", family="bugfix", family_config=config)
    ctx.add_repo(
        minilib_profile(), FIXTURES / "repos" / "minilib", FIXTURES / "indices" / "minilib"
    )
    family = Bugfix()
    family.build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    bugs: dict[str, str] = {}
    decoys: list[str] = []
    for unit in ctx.catalog.list_units(status="validated"):
        assert unit.locus is not None
        if unit.kind == "bug":
            bugs.setdefault(unit.locus.qualname, unit.unit_id)
    for unit in ctx.catalog.list_units(status="validated"):
        assert unit.locus is not None
        if unit.kind == "decoy" and unit.locus.qualname == "truncate":
            decoys.append(unit.unit_id)
    chosen = [bugs["clamp"], bugs["BoundedStack.pop"], *decoys[:1]]
    spec = VariantSpec.create(
        repo_id=MINILIB_REPO_ID,
        repo_asset_version=repo_asset_version(ctx.repo(MINILIB_REPO_ID)),
        family="bugfix",
        family_version=family.version,
        unit_ids=chosen,
        knobs={"decoys": len(decoys[:1])},
    )
    outcome = materialize_variant(family, spec, ctx, tmp_path / "tasks", check_determinism=False)
    assert outcome.task.status == "valid", [g for g in outcome.task.gates if not g.passed]

    oracle = _harbor(outcome.task_dir, "oracle", tmp_path / "jobs-oracle")
    assert oracle["reward"] == 1.0 and oracle["infra_error"] is False
    assert all(u["outcome"] == "solved" for u in oracle["units"])  # type: ignore[attr-defined]
    nop = _harbor(outcome.task_dir, "nop", tmp_path / "jobs-nop")
    assert nop["reward"] == 0.0 and nop["infra_error"] is False
    kinds = {u["unit_id"]: u["outcome"] for u in nop["units"]}  # type: ignore[attr-defined]
    assert kinds[bugs["clamp"]] == "unsolved" and kinds[bugs["BoundedStack.pop"]] == "unsolved"
    assert all(kinds[d] == "solved" for d in decoys[:1])
    reward_json = nop["_reward_json"]
    assert isinstance(reward_json, dict) and reward_json["reward"] == 0.0
