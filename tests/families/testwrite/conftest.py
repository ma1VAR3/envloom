"""Fixtures for the testwrite family tests: one asset build on minilib per module."""

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from envloom.families._common.repo import repo_asset_version
from envloom.families.testwrite import TestwriteFamily
from envloom.schemas._base import KnobValue
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from tests.fakes import MINILIB_REPO_ID, FixtureContext, minilib_context, minilib_profile
from tests.families.testwrite.fakegen import FakeMutantGenerator

MATH = "src/minilib/mathutil.py"
TEXT = "src/minilib/textutil.py"
STACK = "src/minilib/stack.py"


@pytest.fixture(scope="module")
def family() -> TestwriteFamily:
    return TestwriteFamily(generator=FakeMutantGenerator())


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, family: TestwriteFamily) -> FixtureContext:
    ctx = minilib_context(tmp_path_factory.mktemp("tw") / "scratch", family="testwrite")
    family.build_assets(minilib_profile(), ctx)
    return ctx


@pytest.fixture(scope="module")
def units(built: FixtureContext) -> list[Unit]:
    return built.catalog.list_units(family="testwrite", status="validated")


MakeSpec = Callable[..., VariantSpec]


@pytest.fixture(scope="module")
def make_spec(units: list[Unit], family: TestwriteFamily) -> MakeSpec:
    def make(
        file: str,
        knobs: Mapping[str, KnobValue] | None = None,
        qualname: str | None = None,
    ) -> VariantSpec:
        ids = [
            u.unit_id
            for u in units
            if u.locus is not None
            and u.locus.file == file
            and (qualname is None or u.locus.qualname == qualname)
        ]
        return VariantSpec.create(
            repo_id=MINILIB_REPO_ID,
            repo_asset_version=repo_asset_version(minilib_profile()),
            family=family.name,
            family_version=family.version,
            unit_ids=ids,
            knobs=knobs,
        )

    return make


def with_config(
    base: FixtureContext, config: Mapping[str, object], scratch: Path
) -> FixtureContext:
    """A context sharing ``base``'s catalog, storage and repos, with another family config."""
    ctx = FixtureContext(scratch, family="testwrite", family_config=dict(config))  # type: ignore[arg-type]  # JSON-like test config
    ctx.catalog, ctx.storage = base.catalog, base.storage
    ctx._dirs = base._dirs
    return ctx


def agent_view(task: Path, ctx: FixtureContext) -> Path:
    """The emulated ``/app`` of the task's agent container (base fork + overlay)."""
    from envloom.families._common.localrun import emulate_container

    return emulate_container(task, ctx, "environment", task.parent / (task.name + "-view"))
