"""Repository helpers: asset versions, onboarding indices, file trees and package layout."""

import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from envloom.families.base import BuildContext, GateContext, MaterializeContext
from envloom.ids import make_repo_asset_version
from envloom.schemas.assets import CoverageMap, FunctionIndex, FunctionRecord
from envloom.schemas.repo import RepoProfile

__all__ = [
    "RepoIndices",
    "Tree",
    "file_line_range",
    "is_test_file",
    "load_indices",
    "node_file",
    "node_function",
    "package_layout",
    "read_tree",
    "repo_asset_version",
    "suite_root_dirs",
]

#: Directory names never copied from a repository checkout into a task.
EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        ".eggs",
        "node_modules",
        ".envloom_run",
    }
)
#: File suffixes never copied (compiled files could leak removed code; D-24 leak rules).
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})

#: A file tree in memory: POSIX relative path -> (bytes, executable).
Tree = dict[str, tuple[bytes, bool]]

_AnyContext = BuildContext | MaterializeContext | GateContext


def repo_asset_version(profile: RepoProfile) -> str:
    """The ``ra-…`` asset version of an onboarded repository (``docs/02`` §2).

    Derived from the full profile and the onboarding tool version. The onboarding package is
    expected to own this derivation; this helper must stay identical to it.
    """
    return make_repo_asset_version(profile.model_dump(mode="json"), profile.tool_version)


@dataclass(frozen=True, slots=True)
class RepoIndices:
    """Onboarding artifacts a family needs, loaded from local copies."""

    functions: FunctionIndex
    coverage: CoverageMap
    tests_all: tuple[str, ...]
    tests_visible: frozenset[str]
    tests_hidden: frozenset[str]

    def function(self, file: str, qualname: str) -> FunctionRecord | None:
        """The index record of ``file::qualname``, if any."""
        for rec in self.functions.functions:
            if rec.file == file and rec.qualname == qualname:
                return rec
        return None

    def covering(self, file: str, lines: Iterable[int]) -> list[str]:
        """Sorted non-flaky tests that execute any of ``lines`` in ``file``."""
        by_line = self.coverage.files.get(file, {})
        idx = {i for ln in lines for i in by_line.get(str(ln), [])}
        known = set(self.tests_all)
        return sorted(t for t in (self.coverage.tests[i] for i in idx) if t in known)


def _lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_indices(ctx: _AnyContext, repo_id: str) -> RepoIndices:
    """Load the function index, coverage map and test lists of ``repo_id``."""
    functions = FunctionIndex.model_validate_json(
        ctx.repo_asset(repo_id, "function_index").read_text(encoding="utf-8")
    )
    coverage = CoverageMap.model_validate_json(
        ctx.repo_asset(repo_id, "coverage_map").read_text(encoding="utf-8")
    )
    return RepoIndices(
        functions=functions,
        coverage=coverage,
        tests_all=tuple(sorted(set(_lines(ctx.repo_asset(repo_id, "tests_all"))))),
        tests_visible=frozenset(_lines(ctx.repo_asset(repo_id, "tests_visible"))),
        tests_hidden=frozenset(_lines(ctx.repo_asset(repo_id, "tests_hidden"))),
    )


def _excluded(rel: PurePosixPath) -> bool:
    if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts[:-1]):
        return True
    return rel.suffix in EXCLUDED_SUFFIXES or rel.name == ".DS_Store"


def read_tree(root: Path) -> Tree:
    """Read every regular file under ``root`` (sorted), skipping caches, VCS data and bytecode.

    Symlinks are skipped so a task never depends on files outside the checkout.
    """
    tree: Tree = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = PurePosixPath(path.relative_to(root).as_posix())
        if path.is_symlink() or not path.is_file() or _excluded(rel):
            continue
        executable = bool(path.stat().st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
        tree[rel.as_posix()] = (path.read_bytes(), executable)
    return tree


def is_test_file(path: str) -> bool:
    """Whether a repository path is test code (``tests/`` dirs, ``test_*.py``, ``conftest.py``)."""
    p = PurePosixPath(path)
    if any(part in {"tests", "test", "testing"} for part in p.parts[:-1]):
        return True
    return p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py"


def package_layout(files: Iterable[str], tree: Mapping[str, object]) -> tuple[list[str], list[str]]:
    """Top-level importable packages containing ``files`` and their import roots.

    A package is the highest ancestor directory that still has an ``__init__.py``; a top-level
    module without a package is its own "package". Roots are the parents of those packages, with
    ``"."`` always first, ready for pytest's ``-o pythonpath=…``.

    Returns:
        ``(packages, roots)``: sorted POSIX paths relative to the repository root.
    """
    packages: set[str] = set()
    roots: set[str] = set()
    for file in files:
        p = PurePosixPath(file)
        top: PurePosixPath | None = None
        parent = p.parent
        while parent != PurePosixPath(".") and (parent / "__init__.py").as_posix() in tree:
            top = parent
            parent = parent.parent
        pkg = top if top is not None else p
        packages.add(pkg.as_posix())
        roots.add(pkg.parent.as_posix())
    roots.discard(".")
    return sorted(packages), [".", *sorted(roots)]


def suite_root_dirs(tests: Iterable[str]) -> list[str]:
    """Top-level directories (or files) holding the given test node IDs, sorted."""
    roots = set()
    for nid in tests:
        parts = PurePosixPath(node_file(nid)).parts
        roots.add(parts[0] if len(parts) > 1 else node_file(nid))
    return sorted(roots)


def node_file(node_id: str) -> str:
    """The file part of a pytest node ID."""
    return node_id.split("::", 1)[0]


def node_function(node_id: str) -> tuple[str, ...]:
    """Class/function path of a node ID without parametrization, e.g. ``("TestA", "test_x")``."""
    parts = node_id.split("::")[1:]
    if parts:
        parts[-1] = parts[-1].split("[", 1)[0]
    return tuple(parts)


def file_line_range(rec: FunctionRecord) -> range:
    """Lines of a function record (inclusive end)."""
    return range(rec.line_start, rec.line_end + 1)
