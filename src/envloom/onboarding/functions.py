# ruff: noqa: N802  # libcst visitor method names are fixed by the library
"""Step 6 of onboarding: the function index, built statically with libcst (``docs/03``).

Records every module-level function and every method (including methods of nested classes) of the
library; functions nested inside functions are part of their enclosing function. Line numbers are
1-based; ``line_start`` is the ``def`` line (decorators excluded) and ``line_end`` the last line of
the body. ``statements`` counts every statement in the body except the docstring; ``complexity``
is McCabe's cyclomatic complexity (1 + decision points).
"""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import libcst as cst
from libcst.metadata import CodeRange, MetadataWrapper, PositionProvider

from envloom.onboarding.layout import ProjectLayout
from envloom.schemas.assets import FunctionIndex, FunctionRecord
from envloom.schemas.repo import SizeInfo

__all__ = ["build_function_index", "call_name_counts", "measure_size", "parse_module"]

logger = logging.getLogger(__name__)

_PROPERTY_DECORATORS = frozenset({"property", "cached_property", "setter", "getter", "deleter"})


def parse_module(path: Path) -> cst.Module | None:
    """Parse a Python file; ``None`` (with a warning) if libcst cannot parse it."""
    try:
        return cst.parse_module(path.read_bytes())
    except (cst.ParserSyntaxError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("skipping unparsable file %s: %s", path.name, str(exc).splitlines()[0])
        return None


class _CallCounter(cst.CSTVisitor):
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def visit_Call(self, node: cst.Call) -> None:
        func = node.func
        if isinstance(func, cst.Name):
            self.counts[func.value] += 1
        elif isinstance(func, cst.Attribute):
            self.counts[func.attr.value] += 1


def call_name_counts(files: Iterable[Path]) -> Counter[str]:
    """How often each simple name is called (``f(...)`` or ``x.f(...)``) across ``files``."""
    counter = _CallCounter()
    for path in files:
        module = parse_module(path)
        if module is not None:
            module.visit(counter)
    return counter.counts


class _Complexity(cst.CSTVisitor):
    """Statement count and decision points of one function body (nested defs included)."""

    def __init__(self) -> None:
        self.statements = 0
        self.decisions = 0
        self.names: set[str] = set()

    def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> None:
        self.statements += len(node.body)

    def visit_SimpleStatementSuite(self, node: cst.SimpleStatementSuite) -> None:
        self.statements += len(node.body)

    def _compound(self) -> None:
        self.statements += 1

    def visit_If(self, node: cst.If) -> None:
        self._compound()
        self.decisions += 1

    def visit_For(self, node: cst.For) -> None:
        self._compound()
        self.decisions += 1

    def visit_While(self, node: cst.While) -> None:
        self._compound()
        self.decisions += 1

    def visit_Try(self, node: cst.Try) -> None:
        self._compound()

    def visit_TryStar(self, node: cst.TryStar) -> None:
        self._compound()

    def visit_With(self, node: cst.With) -> None:
        self._compound()

    def visit_Match(self, node: cst.Match) -> None:
        self._compound()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        self._compound()

    def visit_ClassDef(self, node: cst.ClassDef) -> None:
        self._compound()

    def visit_ExceptHandler(self, node: cst.ExceptHandler) -> None:
        self.decisions += 1

    def visit_ExceptStarHandler(self, node: cst.ExceptStarHandler) -> None:
        self.decisions += 1

    def visit_MatchCase(self, node: cst.MatchCase) -> None:
        self.decisions += 1

    def visit_IfExp(self, node: cst.IfExp) -> None:
        self.decisions += 1

    def visit_BooleanOperation(self, node: cst.BooleanOperation) -> None:
        self.decisions += 1

    def visit_CompIf(self, node: cst.CompIf) -> None:
        self.decisions += 1

    def visit_Name(self, node: cst.Name) -> None:
        self.names.add(node.value)

    def visit_Attribute(self, node: cst.Attribute) -> None:
        self.names.add(node.attr.value)


def _decorator_names(node: cst.FunctionDef) -> set[str]:
    names = set()
    for dec in node.decorators:
        expr = dec.decorator
        if isinstance(expr, cst.Call):
            expr = expr.func
        if isinstance(expr, cst.Name):
            names.add(expr.value)
        elif isinstance(expr, cst.Attribute):
            names.add(expr.attr.value)
    return names


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__") and len(name) > 4


def _private(name: str) -> bool:
    return name.startswith("_") and not _is_dunder(name)


class _Collector(cst.CSTVisitor):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self) -> None:
        self.found: list[tuple[str, cst.FunctionDef, bool, CodeRange, int]] = []
        self._stack: list[tuple[str, bool]] = []  # (name, is_class)

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        if any(not is_class for _, is_class in self._stack):
            return False
        self._stack.append((node.name.value, True))
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
        self._stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if any(not is_class for _, is_class in self._stack):
            return False
        qual = ".".join([n for n, _ in self._stack] + [node.name.value])
        is_method = bool(self._stack)
        rng = self.get_metadata(PositionProvider, node)
        def_line = self.get_metadata(PositionProvider, node.name).start.line
        self.found.append((qual, node, is_method, rng, def_line))
        self._stack.append((node.name.value, False))
        return False

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        if self._stack and self._stack[-1] == (original_node.name.value, False):
            self._stack.pop()


def _module_private(rel: str, import_root: str) -> bool:
    parts = rel.split("/")
    if import_root != "." and parts and parts[0] == import_root:
        parts = parts[1:]
    stems = [p.removesuffix(".py") for p in parts]
    return any(_private(s) for s in stems if s not in {"__init__", "__main__"})


def _top_level_names(modules: Sequence[cst.Module]) -> set[str]:
    names: set[str] = set()
    for module in modules:
        for stmt in module.body:
            if isinstance(stmt, cst.FunctionDef | cst.ClassDef):
                names.add(stmt.name.value)
                if isinstance(stmt, cst.ClassDef):
                    for inner in stmt.body.body:
                        if isinstance(inner, cst.FunctionDef):
                            names.add(inner.name.value)
    return names


def build_function_index(
    repo_id: str, root: Path, layout: ProjectLayout, *, all_files: Iterable[Path] | None = None
) -> FunctionIndex:
    """Index every function of the library under ``root``.

    Args:
        repo_id: Recorded in the index.
        root: Repository root (the renamed fork).
        layout: Project layout of ``root``.
        all_files: Python files searched for call sites (defaults to every ``.py`` under ``root``).
    """
    lib_files = layout.library_files(root)
    parsed = [(p, m) for p in lib_files if (m := parse_module(p)) is not None]
    internal = _top_level_names([m for _, m in parsed])
    if all_files is None:
        all_files = sorted(p for p in root.rglob("*.py") if ".envloom" not in p.parts)
    calls = call_name_counts(all_files)
    records: list[FunctionRecord] = []
    for path, module in parsed:
        rel = path.relative_to(root).as_posix()
        mod_private = _module_private(rel, layout.import_root)
        collector = _Collector()
        MetadataWrapper(module, unsafe_skip_copy=True).visit(collector)
        for qual, node, is_method, rng, def_line in collector.found:
            body = _Complexity()
            for i, stmt in enumerate(node.body.body):
                if i == 0 and _is_docstring(stmt):
                    continue
                stmt.visit(body)
            if isinstance(node.body, cst.SimpleStatementSuite):
                body.statements = len(node.body.body)
            parts = qual.split(".")
            name = parts[-1]
            records.append(
                FunctionRecord(
                    file=rel,
                    qualname=qual,
                    line_start=def_line,
                    line_end=max(rng.end.line, def_line),
                    statements=body.statements,
                    complexity=1 + body.decisions,
                    public=not mod_private and not any(_private(p) for p in parts),
                    has_docstring=node.get_docstring() is not None,
                    is_method=is_method,
                    is_property=bool(_decorator_names(node) & _PROPERTY_DECORATORS),
                    is_dunder=_is_dunder(name),
                    call_sites=calls.get(name, 0),
                    internal_apis=len((body.names & internal) - {name}),
                )
            )
    records.sort(key=lambda r: (r.file, r.line_start, r.qualname))
    return FunctionIndex(repo_id=repo_id, functions=records)


def _is_docstring(stmt: cst.CSTNode) -> bool:
    return (
        isinstance(stmt, cst.SimpleStatementLine)
        and len(stmt.body) == 1
        and isinstance(stmt.body[0], cst.Expr)
        and isinstance(stmt.body[0].value, cst.SimpleString | cst.ConcatenatedString)
    )


def measure_size(root: Path, layout: ProjectLayout) -> SizeInfo:
    """Library size: non-blank, non-comment lines, files under the packages, and modules."""
    lib_files = layout.library_files(root)
    loc = 0
    for path in lib_files:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                loc += 1
    base = root / layout.import_root
    files = sum(
        1
        for pkg in layout.packages
        for p in (base / pkg).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ) + len(layout.modules)
    return SizeInfo(loc=loc, files=files, modules=len(lib_files))
