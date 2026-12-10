# ruff: noqa: N802  # libcst transformer method names are fixed by the library
"""Test groups and the visible tree shipped in the repo base image (``docs/03`` §2 step 9).

Hidden tests must not exist in the repo base image, so the visible/hidden split is made over
*source definitions*, not over pytest node IDs: all node IDs produced by one test function (its
parametrized cases, and inherited copies in subclasses within the same file) form one **test
group** that is entirely visible or entirely hidden. Removing a hidden group's definition from the
visible tree then removes exactly its tests.

Node IDs whose definition cannot be located statically (tests inherited from another module,
generated tests, doctests in library modules or docs) are **unprunable** and always visible.
"""

import ast
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst

__all__ = ["TestGroups", "build_visible_tree", "group_tests", "strip_hidden_tests"]

_PARAM = re.compile(r"\[.*\]$")


@dataclass(slots=True)
class _FileDefs:
    functions: set[str] = field(default_factory=set)
    classes: dict[str, tuple[set[str], list[str]]] = field(default_factory=dict)
    """Class name -> (method names, base class names)."""


def _file_defs(path: Path) -> _FileDefs | None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    defs = _FileDefs()
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            defs.functions.add(stmt.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = {
                n.name for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            }
            bases = [
                b.id if isinstance(b, ast.Name) else b.attr
                for b in node.bases
                if isinstance(b, ast.Name | ast.Attribute)
            ]
            defs.classes.setdefault(node.name, (methods, bases))
    return defs


def _defining_class(defs: _FileDefs, cls: str, method: str, seen: set[str]) -> str | None:
    if cls in seen or cls not in defs.classes:
        return None
    seen.add(cls)
    methods, bases = defs.classes[cls]
    if method in methods:
        return cls
    for base in bases:
        found = _defining_class(defs, base, method, seen)
        if found is not None:
            return found
    return None


def _root_defining_class(defs: _FileDefs, cls: str, method: str) -> str | None:
    """The most basic module class defining ``method`` along ``cls``'s inheritance chain.

    An override (pyparsing's ``Test04_WithPackrat.test000_…`` over ``Test02_WithoutPackrat``)
    shares the group of the base definition: removing only the override would leave the node ID
    collecting the inherited base method.
    """
    owner = _defining_class(defs, cls, method, set())
    seen: set[str] = set()
    while owner is not None and owner not in seen:
        seen.add(owner)
        parent = None
        for base in defs.classes[owner][1]:
            parent = _defining_class(defs, base, method, set(seen))
            if parent is not None:
                break
        if parent is None:
            return owner
        owner = parent
    return owner


def _definers(defs: _FileDefs, cls: str, method: str, seen: set[str]) -> set[str]:
    """Every module class along ``cls``'s inheritance chain that defines ``method``."""
    if cls in seen or cls not in defs.classes:
        return set()
    seen.add(cls)
    methods, bases = defs.classes[cls]
    found = {cls} if method in methods else set()
    for base in bases:
        found |= _definers(defs, base, method, seen)
    return found


@dataclass(slots=True)
class TestGroups:
    """Mapping of node IDs to test groups."""

    __test__ = False  # not a pytest test class

    group_of: dict[str, str]
    """Node ID -> group key (``file::func`` or ``file::Class::method``; node ID if unprunable)."""
    prunable: set[str]
    """Group keys whose definition can be removed from the source."""

    def members(self) -> dict[str, list[str]]:
        """Group key -> sorted node IDs."""
        out: dict[str, list[str]] = {}
        for node, group in sorted(self.group_of.items()):
            out.setdefault(group, []).append(node)
        return out


def group_tests(root: Path, node_ids: Iterable[str]) -> TestGroups:
    """Assign every node ID under ``root`` to its test group."""
    cache: dict[str, _FileDefs | None] = {}
    group_of: dict[str, str] = {}
    prunable: set[str] = set()
    for node in sorted(set(node_ids)):
        path, sep, rest = node.partition("::")
        parts = [_PARAM.sub("", p) for p in rest.split("::")] if sep else []
        if not parts or not path.endswith(".py"):
            group_of[node] = node
            continue
        if path not in cache:
            cache[path] = _file_defs(root / path)
        defs = cache[path]
        key: str | None = None
        if defs is not None and len(parts) == 1 and parts[0] in defs.functions:
            key = f"{path}::{parts[0]}"
        elif defs is not None and len(parts) >= 2:
            owner = _root_defining_class(defs, parts[-2], parts[-1])
            if owner is not None:
                key = f"{path}::{owner}::{parts[-1]}"
        if key is None:
            group_of[node] = node
        else:
            group_of[node] = key
            prunable.add(key)
    return TestGroups(group_of=group_of, prunable=prunable)


def _nodeid_key(nodeid: str) -> tuple[str, ...]:
    """``(class..., function)`` of a node ID without file and parameters."""
    rest = nodeid.split("::")[1:]
    if rest:
        rest[-1] = rest[-1].split("[", 1)[0]
    return tuple(rest)


class _DropTests(cst.CSTTransformer):
    """Remove functions/methods whose ``(class..., name)`` key is in ``drop``."""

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


def strip_hidden_tests(root: Path, all_tests: Iterable[str], hidden: Iterable[str]) -> set[str]:
    """Remove hidden tests from the test files under ``root`` (in place).

    Same rules as the families' visible-tree builder, so both produce byte-identical trees:
    files whose tests (among ``all_tests``) are all hidden are deleted; in mixed files every test
    function with at least one hidden node ID (any parametrization) is removed, keyed by the node
    ID's ``(class..., function)``; files not mentioned in ``all_tests`` are kept; unparsable mixed
    files are deleted. Extension: a hidden test inherited from (or overriding) a method of a base
    class defined in the same file also removes every definition along that chain (otherwise the
    node ID would still collect the base method).

    Returns:
        The visible node IDs that remain shipped.
    """
    hidden_set = set(hidden)
    by_file: dict[str, list[str]] = {}
    for nodeid in sorted(set(all_tests)):
        by_file.setdefault(nodeid.split("::", 1)[0], []).append(nodeid)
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
        drop = {_nodeid_key(n) for n in hidden_here}
        defs = _file_defs(path)
        if defs is not None:
            for key in list(drop):
                if len(key) >= 2:
                    drop |= {(c, key[-1]) for c in _definers(defs, key[-2], key[-1], set())}
        try:
            module = cst.parse_module(path.read_text(encoding="utf-8"))
        except cst.ParserSyntaxError:
            path.unlink()
            continue
        path.write_text(module.visit(_DropTests(drop)).code, encoding="utf-8")
        shipped.update(n for n in nodeids if _nodeid_key(n) not in drop)
    return shipped


def build_visible_tree(
    fork: Path, dest: Path, all_tests: Iterable[str], hidden: Iterable[str]
) -> set[str]:
    """Copy ``fork`` to ``dest`` without bytecode, caches and hidden tests.

    Returns the visible node IDs still shipped (see :func:`strip_hidden_tests`).
    """
    shutil.copytree(
        fork,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache", ".envloom"),
    )
    return strip_hidden_tests(dest, all_tests, hidden)
