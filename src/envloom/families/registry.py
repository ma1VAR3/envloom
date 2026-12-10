"""Registry of task family plugins.

Families register explicitly (:func:`register_family`) or are discovered from installed packages
through the ``envloom.families`` entry-point group, so third parties can ship families without
changing envloom. Entry points are loaded once, on the first lookup, so the registry is complete
without any start-up call; after that it is only read.
"""

import logging
import threading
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
_LOAD_LOCK = threading.Lock()
_ENTRY_POINTS_LOADED = False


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
    _ensure_entry_points()
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY)) or "none"
        raise FamilyNotFoundError(
            f"unknown task family {name!r} (registered: {available})"
        ) from None


def list_families() -> list[str]:
    """Names of registered families (including installed entry points), sorted."""
    _ensure_entry_points()
    return sorted(_REGISTRY)


def _ensure_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    with _LOAD_LOCK:
        if not _ENTRY_POINTS_LOADED:
            load_entry_point_families()
            _ENTRY_POINTS_LOADED = True


def load_entry_point_families() -> list[str]:
    """Register families exposed via the ``envloom.families`` entry-point group.

    Each entry point must resolve to a zero-argument callable returning a :class:`Family` (a class
    works). Already-registered names are skipped with a warning. Returns the newly registered names.
    """
    global _ENTRY_POINTS_LOADED
    _ENTRY_POINTS_LOADED = True
    added = []
    for ep in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        factory = ep.load()
        family = factory()
        if family.name in _REGISTRY:
            if type(_REGISTRY[family.name]) is type(family):
                continue  # already loaded from this entry point
            _log.warning("family %r from entry point %r already registered", family.name, ep.value)
            continue
        register_family(family)
        added.append(family.name)
    return added


def clear_registry(*, load_entry_points: bool = True) -> None:
    """Remove all registered families (for tests).

    With ``load_entry_points=False`` installed entry points are not loaded on the next lookup, so
    the registry stays empty until families are registered explicitly.
    """
    global _ENTRY_POINTS_LOADED
    _REGISTRY.clear()
    _ENTRY_POINTS_LOADED = not load_entry_points
