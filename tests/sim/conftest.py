"""Shared fixtures for the simulator tests."""

import pytest

from envloom.sim import SimWorld, WorldConfig

SMALL = WorldConfig(seed=11, n_repos=3, units_per_repo=12)


@pytest.fixture(scope="session")
def world() -> SimWorld:
    """A small synthetic world (3 repos x 12 units)."""
    return SimWorld.generate(SMALL)
