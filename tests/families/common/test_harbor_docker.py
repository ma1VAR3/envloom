"""Real Harbor 0.27.0 runs (free ``oracle``/``nop`` agents) on one task of each family.

Opt-in: ``uv run pytest -m docker tests/families/common/test_harbor_docker.py``. Needs Docker and
network access to pull ``python:3.12-slim`` and pytest while building the stand-in base image.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from envloom.families._common.repo import load_indices, read_tree, repo_asset_version
from envloom.families._common.units import base_tree
from envloom.families.base import Family
from envloom.families.reconstruct import ReconstructFamily
from envloom.families.testwrite import TestwriteFamily
from envloom.schemas.variant import VariantSpec
from tests.fakes import MINILIB_REPO_ID, FixtureContext, minilib_context, minilib_profile
from tests.families.testwrite.fakegen import FakeMutantGenerator

pytestmark = pytest.mark.docker

HARBOR = ["uvx", "--from", "harbor==0.27.0", "harbor"]
BASE_TAG = "envloom-test/minilib-base:local"


def _build_base_image(ctx: FixtureContext, workdir: Path) -> str:
    """Stand-in for the onboarding base image: python + pytest + the fork without hidden tests."""
    tree = base_tree(read_tree(ctx.repo_dir(MINILIB_REPO_ID)), load_indices(ctx, MINILIB_REPO_ID))
    for rel, (data, _) in tree.items():
        dst = workdir / "app" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    (workdir / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir pytest==8.4.1\n"
        "COPY app/ /app/\n"
        "WORKDIR /app\n"
    )
    subprocess.run(
        ["docker", "build", "-q", "-t", BASE_TAG, str(workdir)],
        check=True,
        capture_output=True,
        timeout=900,
    )
    return BASE_TAG


def _harbor(task: Path, agent: str, jobs: Path) -> dict[str, object]:
    proc = subprocess.run(
        [*HARBOR, "run", "-p", str(task), "-a", agent, "-o", str(jobs), "-n", "1"],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    units = sorted(jobs.rglob("units.json"))
    assert units, f"no units.json from harbor ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    reward = float(next(iter(sorted(jobs.rglob("reward.txt")))).read_text())
    return {"reward": reward, "units": json.loads(units[0].read_text())}


def _task(family: Family, ctx: FixtureContext, out: Path, pick: str) -> Path:
    family.build_assets(minilib_profile(), ctx)
    units = [
        u
        for u in ctx.catalog.list_units(family=family.name, status="validated")
        if u.locus is not None and u.locus.file == pick
    ]
    spec = VariantSpec.create(
        repo_id=MINILIB_REPO_ID,
        repo_asset_version=repo_asset_version(minilib_profile()),
        family=family.name,
        family_version=family.version,
        unit_ids=[u.unit_id for u in units][:3],
    )
    family.materialize(spec, out, ctx)
    return out


@pytest.fixture(scope="module")
def base_image(tmp_path_factory: pytest.TempPathFactory) -> str:
    if shutil.which("docker") is None or shutil.which("uvx") is None:
        pytest.skip("docker and uvx are required")
    ctx = minilib_context(tmp_path_factory.mktemp("img") / "s")
    return _build_base_image(ctx, tmp_path_factory.mktemp("ctx"))


@pytest.mark.parametrize("name", ["reconstruct", "testwrite"])
def test_harbor_oracle_and_nop(name: str, base_image: str, tmp_path: Path) -> None:
    config = {"base_image": base_image}
    ctx = minilib_context(tmp_path / "s", family=name, family_config=config)
    family: Family
    if name == "reconstruct":
        family = ReconstructFamily()
        pick = "src/minilib/textutil.py"
    else:
        family = TestwriteFamily(generator=FakeMutantGenerator())
        pick = "src/minilib/mathutil.py"
    task = _task(family, ctx, tmp_path / "task", pick)
    oracle = _harbor(task, "oracle", tmp_path / "jobs-oracle")
    nop = _harbor(task, "nop", tmp_path / "jobs-nop")
    assert oracle["reward"] == 1.0, oracle
    assert nop["reward"] == 0.0, nop
    oracle_units = oracle["units"]
    assert isinstance(oracle_units, dict) and oracle_units["infra_error"] is False
    assert all(u["outcome"] == "solved" for u in oracle_units["units"])
