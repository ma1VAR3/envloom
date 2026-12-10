"""Shared fixtures for the simulator tests: a small world and a synthetic workspace."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from envloom.sim import SimWorld, WorldConfig, create_synthetic_workspace
from envloom.workspace import Workspace

SMALL = WorldConfig(seed=11, n_repos=3, units_per_repo=12)


@pytest.fixture(scope="session")
def world() -> SimWorld:
    """A small synthetic world (3 repos x 12 units)."""
    return SimWorld.generate(SMALL)


@pytest.fixture
def synthetic_ws(tmp_path: Path) -> Iterator[Workspace]:
    """A synthetic workspace over :data:`SMALL` on local storage and SQLite."""
    ws = create_synthetic_workspace(
        tmp_path / "ws",
        SMALL,
        config={"resources": {"local_cache_dir": str(tmp_path / "cache")}},
    )
    with ws:
        yield ws
