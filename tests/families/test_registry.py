"""Tests for the family registry."""

from collections.abc import Iterator

import pytest

from envloom.errors import DuplicateFamilyError, FamilyNotFoundError
from envloom.families.base import Family
from envloom.families.registry import clear_registry, get_family, list_families, register_family


class _Named:
    """Minimal stand-in; the registry only relies on ``name``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.version = "1"


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    clear_registry(load_entry_points=False)
    yield
    clear_registry()


def _fam(name: str) -> Family:
    return _Named(name)  # type: ignore[return-value]  # registry uses only .name


def test_register_and_get() -> None:
    fam = _fam("bugfix")
    register_family(fam)
    assert get_family("bugfix") is fam
    assert list_families() == ["bugfix"]


def test_duplicates_and_replace() -> None:
    register_family(_fam("bugfix"))
    with pytest.raises(DuplicateFamilyError):
        register_family(_fam("bugfix"))
    newer = _fam("bugfix")
    register_family(newer, replace=True)
    assert get_family("bugfix") is newer


def test_unknown_family_lists_available() -> None:
    register_family(_fam("detect"))
    with pytest.raises(FamilyNotFoundError, match="registered: detect"):
        get_family("bugfix")


@pytest.mark.parametrize("bad", ["BugFix", "bug-fix", "", "1x"])
def test_rejects_bad_names(bad: str) -> None:
    with pytest.raises(ValueError):
        register_family(_fam(bad))


def test_entry_points_load_on_first_lookup() -> None:
    clear_registry()
    assert get_family("bugfix").name == "bugfix"
    assert {"bugfix", "reconstruct", "testwrite"} <= set(list_families())
