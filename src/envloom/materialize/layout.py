"""Repository layout helpers shared by families: package location and visible test trees.

Visible/hidden splits are per pytest node ID (``docs/03`` §2 step 9) while files hold both kinds,
so agent-facing trees are produced by removing hidden tests from shipped test files. Removal works
on test functions: a function whose node IDs are not *all* visible (e.g. a parametrized test with
one hidden case) is removed entirely, so hidden cases never leak [DEFAULT, ``docs/05`` §3].
"""

# libcst visitor methods are named after node types.

from collections.abc import Iterable, Sequence
from pathlib import Path

from envloom.errors import EnvloomError
from envloom.onboarding.visible import strip_hidden_tests

__all__ = [
    "LayoutError",
    "find_package_dir",
    "nodeid_file",
    "nodeid_key",
    "pythonpath_for",
    "ship_visible_tests",
]


class LayoutError(EnvloomError):
    """The repository layout is not supported (e.g. no importable package found)."""


def nodeid_file(nodeid: str) -> str:
    """File part of a pytest node ID."""
    return nodeid.split("::", 1)[0]


def nodeid_key(nodeid: str) -> tuple[str, ...]:
    """``(class..., function)`` of a node ID without file and parameters."""
    rest = nodeid.split("::")[1:]
    if rest:
        rest[-1] = rest[-1].split("[", 1)[0]
    return tuple(rest)


def find_package_dir(repo_dir: Path, namespace: str, files: Iterable[str]) -> str:
    """Repository-relative directory of the importable package (e.g. ``src/minilib``).

    Prefers the path component named like the fork namespace; otherwise walks up from the first
    source file while the parent is a package.

    Raises:
        LayoutError: If no package directory can be found.
    """
    candidates = sorted(set(files))
    for file in candidates:
        parts = Path(file).parts
        if namespace in parts[:-1]:
            idx = parts.index(namespace)
            pkg = Path(*parts[: idx + 1])
            if (repo_dir / pkg / "__init__.py").is_file():
                return pkg.as_posix()
    for file in candidates:
        path = Path(file).parent
        if not (repo_dir / path / "__init__.py").is_file():
            continue
        while path.parent != Path() and (repo_dir / path.parent / "__init__.py").is_file():
            path = path.parent
        return path.as_posix()
    raise LayoutError(f"no package directory found for namespace {namespace!r}")


def pythonpath_for(package_dir: str) -> list[str]:
    """``-o pythonpath`` entries: the package's parent directory and the repository root."""
    parent = Path(package_dir).parent.as_posix()
    return sorted({parent if parent else ".", "."})


def ship_visible_tests(root: Path, all_tests: Sequence[str], hidden: Iterable[str]) -> set[str]:
    """Remove hidden tests from the test files under ``root`` (modified in place).

    Delegates to :func:`envloom.onboarding.strip_hidden_tests`, which also builds the repo base
    image's ``/app``, so emulated trees and the real image can never differ.

    Returns:
        The visible node IDs that remain shipped (the agent can run them).
    """
    return strip_hidden_tests(root, all_tests, hidden)
