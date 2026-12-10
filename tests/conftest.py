"""Shared fixtures for the envloom test suite."""

import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def minilib_src() -> Path:
    """Read-only path of the ``minilib`` fixture repository (do not modify it)."""
    return FIXTURES / "repos" / "minilib"


@pytest.fixture
def minilib_copy(tmp_path: Path, minilib_src: Path) -> Path:
    """A writable copy of the ``minilib`` fixture repository."""
    dst = tmp_path / "minilib"
    shutil.copytree(minilib_src, dst)
    return dst
