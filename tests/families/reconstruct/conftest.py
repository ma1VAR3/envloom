"""Fixtures for the reconstruct family tests: one asset build on minilib per module."""

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from envloom.families._common.repo import repo_asset_version
from envloom.families.reconstruct import ReconstructFamily
from envloom.schemas._base import KnobValue
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from tests.fakes import MINILIB_REPO_ID, FixtureContext, minilib_context, minilib_profile


@pytest.fixture(scope="module")
def family() -> ReconstructFamily:
    return ReconstructFamily()


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, family: ReconstructFamily) -> FixtureContext:
    ctx = minilib_context(tmp_path_factory.mktemp("rc") / "scratch", family="reconstruct")
    family.build_assets(minilib_profile(), ctx)
    return ctx


@pytest.fixture(scope="module")
def units(built: FixtureContext) -> dict[str, Unit]:
    """Validated units by qualname."""
    return {
        u.locus.qualname: u
        for u in built.catalog.list_units(family="reconstruct", status="validated")
        if u.locus is not None
    }


MakeSpec = Callable[..., VariantSpec]


@pytest.fixture(scope="module")
def make_spec(units: dict[str, Unit], family: ReconstructFamily) -> MakeSpec:
    def make(qualnames: list[str], knobs: Mapping[str, KnobValue] | None = None) -> VariantSpec:
        return VariantSpec.create(
            repo_id=MINILIB_REPO_ID,
            repo_asset_version=repo_asset_version(minilib_profile()),
            family=family.name,
            family_version=family.version,
            unit_ids=[units[q].unit_id for q in qualnames],
            knobs=knobs,
        )

    return make


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "task"


def with_config(
    base: FixtureContext, config: Mapping[str, object], scratch: Path
) -> FixtureContext:
    """A context sharing ``base``'s catalog, storage and repos, with another family config."""
    ctx = FixtureContext(scratch, family="reconstruct", family_config=dict(config))  # type: ignore[arg-type]  # JSON-like test config
    ctx.catalog, ctx.storage = base.catalog, base.storage
    ctx._dirs = base._dirs
    return ctx


def agent_view(task: Path, ctx: FixtureContext) -> Path:
    """The emulated ``/app`` of the task's agent container (base fork + overlay)."""
    from envloom.families._common.localrun import emulate_container

    return emulate_container(task, ctx, "environment", task.parent / (task.name + "-view"))
