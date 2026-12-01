"""Registry of task family plugins.

Families register explicitly (:func:`register_family`) or are discovered from installed packages
through the ``envloom.families`` entry-point group, so third parties can ship families without
changing envloom.
"""

import logging
from importlib.metadata import entry_points

from envloom.errors import DuplicateFamilyError, FamilyNotFoundError
from envloom.families.base import Family

__all__ = [
    "ENTRY_POINT_GROUP",
    "clear_registry",
    "get_family",
    "list_families",
    "load_entry_point_families",
    "register_family",
]

ENTRY_POINT_GROUP = "envloom.families"

_log = logging.getLogger(__name__)
_REGISTRY: dict[str, Family] = {}


def register_family(family: Family, *, replace: bool = False) -> None:
    """Register a family instance under ``family.name``.

    Raises:
        DuplicateFamilyError: If the name is taken and ``replace`` is false.
        ValueError: If the name is not a lowercase identifier.
    """
    name = family.name
    if not name.isidentifier() or name != name.lower():
        raise ValueError(f"family name must be a lowercase identifier, got {name!r}")
    if name in _REGISTRY and not replace:
        raise DuplicateFamilyError(f"family {name!r} is already registered")
    _REGISTRY[name] = family


def get_family(name: str) -> Family:
    """Return the registered family called ``name``.

    Raises:
        FamilyNotFoundError: If no such family is registered; lists the available names.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY)) or "none"
        raise FamilyNotFoundError(
            f"unknown task family {name!r} (registered: {available})"
        ) from None


def list_families() -> list[str]:
    """Names of registered families, sorted."""
    return sorted(_REGISTRY)


def load_entry_point_families() -> list[str]:
    """Register families exposed via the ``envloom.families`` entry-point group.

    Each entry point must resolve to a zero-argument callable returning a :class:`Family` (a class
    works). Already-registered names are skipped with a warning. Returns the newly registered names.
    """
    added = []
    for ep in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        factory = ep.load()
        family = factory()
        if family.name in _REGISTRY:
            _log.warning("family %r from entry point %r already registered", family.name, ep.value)
            continue
        register_family(family)
        added.append(family.name)
    return added


def clear_registry() -> None:
    """Remove all registered families (for tests)."""
    _REGISTRY.clear()
