"""Repository layout helpers shared by families: package location and visible test trees.

Visible/hidden splits are per pytest node ID (``docs/03`` §2 step 9) while files hold both kinds,
so agent-facing trees are produced by removing hidden tests from shipped test files. Removal works
on test functions: a function whose node IDs are not *all* visible (e.g. a parametrized test with
one hidden case) is removed entirely, so hidden cases never leak [DEFAULT, ``docs/05`` §3].
"""

# libcst visitor methods are named after node types.
# ruff: noqa: N802

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import libcst as cst

from envloom.errors import EnvloomError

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


class _DropTests(cst.CSTTransformer):
    def __init__(self, drop: set[tuple[str, ...]]) -> None:
        super().__init__()
        self.drop = drop
        self._classes: list[str] = []

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._classes.append(node.name.value)
        return True

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef | cst.RemovalSentinel:
        self._classes.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return False

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef | cst.RemovalSentinel:
        key = (*self._classes, original_node.name.value)
        return cst.RemoveFromParent() if key in self.drop else updated_node


def ship_visible_tests(root: Path, all_tests: Sequence[str], hidden: Iterable[str]) -> set[str]:
    """Remove hidden tests from the test files under ``root`` (modified in place).

    Files whose tests are all hidden are deleted; mixed files lose every test function that has
    at least one hidden node ID. Files not mentioned in ``all_tests`` (helpers, data) are kept.

    Returns:
        The visible node IDs that remain shipped (the agent can run them).
    """
    hidden_set = set(hidden)
    by_file: dict[str, list[str]] = defaultdict(list)
    for nodeid in all_tests:
        by_file[nodeid_file(nodeid)].append(nodeid)
    shipped: set[str] = set()
    for file in sorted(by_file):
        nodeids = by_file[file]
        path = root / file
        hidden_here = [n for n in nodeids if n in hidden_set]
        if not hidden_here:
            shipped.update(nodeids)
            continue
        if len(hidden_here) == len(nodeids) or not path.is_file():
            path.unlink(missing_ok=True)
            continue
        drop = {nodeid_key(n) for n in hidden_here}
        try:
            module = cst.parse_module(path.read_text(encoding="utf-8"))
        except cst.ParserSyntaxError:
            path.unlink()
            continue
        path.write_text(module.visit(_DropTests(drop)).code, encoding="utf-8")
        shipped.update(n for n in nodeids if nodeid_key(n) not in drop)
    return shipped
