"""A minimal deterministic semantics-preserving rewrite (``docs/18`` §3 step 4).

Tests that pass on the original code but fail on this rewrite depend on source text rather than
behavior (hashing files, ``inspect.getsource``, line numbers). The rewrite renames local
variables, strips comments and, at the ``full`` level, docstrings. It is validated at build time
by running the repository's own tests on it. This is a stand-in until the shared rewrite utility
of the bugfix pipeline exists.
"""

from collections.abc import Sequence
from typing import Literal

import libcst as cst
from libcst.metadata import FunctionScope, MetadataWrapper, ScopeProvider

from envloom.families._common.cst import docstring_stmt, parse

__all__ = ["REWRITE_LEVELS", "RewriteLevel", "rewrite_source"]

RewriteLevel = Literal["full", "keep_docstrings"]
"""``full`` renames locals and strips comments and docstrings; the other level keeps docstrings."""

#: Levels tried in order at build time; the first one the repository's tests accept is used.
REWRITE_LEVELS: tuple[RewriteLevel, ...] = ("full", "keep_docstrings")

_DYNAMIC = frozenset({"locals", "vars", "eval", "exec", "globals"})


class _Names(cst.CSTVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()
        self.declared: set[str] = set()
        self.dynamic = False

    def visit_Name(self, node: cst.Name) -> None:  # noqa: N802
        self.names.add(node.value)
        if node.value in _DYNAMIC:
            self.dynamic = True

    def visit_Global(self, node: cst.Global) -> None:  # noqa: N802
        self.declared.update(n.name.value for n in node.names)

    def visit_Nonlocal(self, node: cst.Nonlocal) -> None:  # noqa: N802
        self.declared.update(n.name.value for n in node.names)


def _rename_map(wrapper: MetadataWrapper, taken: set[str], declared: set[str]) -> dict[int, str]:
    """Map ``id(Name node)`` to its new name for every safely renameable local variable."""
    scopes = wrapper.resolve(ScopeProvider)
    function_scopes: list[FunctionScope] = []
    for scope in scopes.values():  # traversal order, hence deterministic
        if (
            isinstance(scope, FunctionScope)
            and scope not in function_scopes
            and not _uses_introspection(scope)
        ):
            function_scopes.append(scope)
    renames: dict[int, str] = {}
    for scope in function_scopes:
        by_name: dict[str, list[cst.CSTNode]] = {}
        for assignment in scope.assignments:
            by_name.setdefault(assignment.name, []).append(assignment.node)  # type: ignore[attr-defined]  # Assignment.node
        for name in sorted(by_name):
            nodes = by_name[name]
            if name in declared or not all(isinstance(n, cst.Name) for n in nodes):
                continue  # parameters, imports, nested defs, global/nonlocal: keep
            if name.startswith("__") or name == "_":
                continue
            new = _fresh(name, taken)
            taken.add(new)
            for assignment in scope.assignments[name]:
                renames[id(assignment.node)] = new  # type: ignore[attr-defined]  # Assignment.node
                for ref in assignment.references:
                    if isinstance(ref.node, cst.Name):
                        renames[id(ref.node)] = new
    return renames


def _uses_introspection(scope: FunctionScope) -> bool:
    """Whether the function calls ``locals()``/``eval``-style builtins (renaming is unsafe)."""
    node = getattr(scope, "node", None)
    if not isinstance(node, cst.CSTNode):
        return True
    names = _Names()
    node.visit(names)
    return names.dynamic


def _fresh(name: str, taken: set[str]) -> str:
    i = 1
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}"


class _Rewriter(cst.CSTTransformer):
    def __init__(self, renames: dict[int, str], strip_docstrings: bool) -> None:
        self.renames = renames
        self.strip_docstrings = strip_docstrings

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:  # noqa: N802
        new = self.renames.get(id(original_node))
        return updated_node.with_changes(value=new) if new else updated_node

    def leave_EmptyLine(  # noqa: N802
        self, original_node: cst.EmptyLine, updated_node: cst.EmptyLine
    ) -> cst.EmptyLine | cst.RemovalSentinel:
        return cst.RemoveFromParent() if updated_node.comment is not None else updated_node

    def leave_TrailingWhitespace(  # noqa: N802
        self, original_node: cst.TrailingWhitespace, updated_node: cst.TrailingWhitespace
    ) -> cst.TrailingWhitespace:
        if updated_node.comment is None:
            return updated_node
        return updated_node.with_changes(comment=None, whitespace=cst.SimpleWhitespace(""))

    def _strip(self, body: Sequence[cst.BaseStatement]) -> list[cst.BaseStatement]:
        stmts = list(body)
        if self.strip_docstrings and docstring_stmt(list(stmts)) is not None:
            stmts = stmts[1:]
        return stmts or [cst.SimpleStatementLine([cst.Pass()])]

    def leave_FunctionDef(  # noqa: N802
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        body = updated_node.body
        if isinstance(body, cst.IndentedBlock):
            return updated_node.with_changes(body=body.with_changes(body=self._strip(body.body)))
        return updated_node

    def leave_ClassDef(  # noqa: N802
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef:
        body = updated_node.body
        if isinstance(body, cst.IndentedBlock):
            return updated_node.with_changes(body=body.with_changes(body=self._strip(body.body)))
        return updated_node

    def leave_Module(  # noqa: N802
        self, original_node: cst.Module, updated_node: cst.Module
    ) -> cst.Module:
        stmts = list(updated_node.body)
        if self.strip_docstrings and docstring_stmt(list(stmts)) is not None:
            stmts = stmts[1:]
        return updated_node.with_changes(body=stmts)


def rewrite_source(source: str, level: RewriteLevel = "full", file: str = "") -> str:
    """Rewrite ``source`` without changing its behavior (deterministic).

    Local variables of functions that do not use ``locals()``/``eval``-style introspection are
    renamed to ``<name>_<k>``; comments are removed; at level ``full`` docstrings are removed.
    """
    module = parse(source, file)
    names = _Names()
    module.visit(names)
    wrapper = MetadataWrapper(module)
    renames = _rename_map(wrapper, set(names.names), names.declared)
    new = wrapper.module.visit(_Rewriter(renames, strip_docstrings=level == "full"))
    return new.code
