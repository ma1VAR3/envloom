"""Static source transformations with libcst (no repository code is executed)."""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Literal

import libcst as cst

from envloom.errors import EnvloomError

__all__ = [
    "StubStyle",
    "body_text",
    "docstring_stmt",
    "drop_tests",
    "find_function",
    "function_qualnames",
    "is_delegation",
    "keep_only_tests",
    "normalize_code",
    "rewrite_functions",
    "signature_stub",
    "signature_stubs",
    "stub_function",
]

StubStyle = Literal["raise", "pass", "delete"]

#: Callback that rewrites one function; returning ``None`` deletes it.
FunctionEdit = Callable[[cst.FunctionDef], cst.FunctionDef | None]

_EMPTY = cst.Module(body=[])
_WS = re.compile(r"\s+")


class CstError(EnvloomError):
    """A source file could not be parsed or a function was not found."""


def parse(source: str, file: str = "<source>") -> cst.Module:
    """Parse ``source`` or raise :class:`CstError`."""
    try:
        return cst.parse_module(source)
    except cst.ParserSyntaxError as exc:
        raise CstError(f"cannot parse {file}: {exc}") from exc


class _Qualnames(cst.CSTVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.found: dict[str, list[cst.FunctionDef]] = {}

    def visit_ClassDef(self, node: cst.ClassDef) -> None:  # noqa: N802
        self.stack.append(node.name.value)

    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:  # noqa: N802
        self.stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:  # noqa: N802
        qualname = ".".join([*self.stack, node.name.value])
        self.found.setdefault(qualname, []).append(node)
        self.stack.extend([node.name.value, "<locals>"])

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:  # noqa: N802
        del self.stack[-2:]


def find_function(module: cst.Module, qualname: str) -> cst.FunctionDef:
    """The single function ``qualname`` of ``module`` (``Class.method`` style).

    Raises:
        CstError: If the function is missing or defined more than once.
    """
    visitor = _Qualnames()
    module.visit(visitor)
    found = visitor.found.get(qualname, [])
    if len(found) != 1:
        raise CstError(f"expected one definition of {qualname!r}, found {len(found)}")
    return found[0]


def _body_statements(node: cst.FunctionDef) -> list[cst.BaseStatement | cst.BaseSmallStatement]:
    body = node.body
    if isinstance(body, cst.IndentedBlock):
        return list(body.body)
    return list(body.body)


def docstring_stmt(
    statements: list[cst.BaseStatement | cst.BaseSmallStatement],
) -> cst.BaseStatement | cst.BaseSmallStatement | None:
    """The leading docstring statement of a body, if any."""
    if not statements:
        return None
    first = statements[0]
    expr: cst.BaseSmallStatement | None = None
    if isinstance(first, cst.SimpleStatementLine) and len(first.body) == 1:
        expr = first.body[0]
    elif isinstance(first, cst.Expr):
        expr = first
    if isinstance(expr, cst.Expr) and isinstance(
        expr.value, cst.SimpleString | cst.ConcatenatedString
    ):
        return first
    return None


def body_text(node: cst.FunctionDef) -> str:
    """Source of the function body without its docstring."""
    stmts = _body_statements(node)
    if docstring_stmt(stmts) is not None:
        stmts = stmts[1:]
    return "\n".join(_EMPTY.code_for_node(s) for s in stmts)


def normalize_code(text: str) -> str:
    """Collapse all whitespace so formatting changes do not hide a copy."""
    return _WS.sub(" ", text).strip()


def is_delegation(node: cst.FunctionDef) -> bool:
    """Whether the body (minus docstring) is one call, or returns a call, name or attribute."""
    stmts = _body_statements(node)
    if docstring_stmt(stmts) is not None:
        stmts = stmts[1:]
    if len(stmts) != 1:
        return False
    stmt = stmts[0]
    small = stmt.body[0] if isinstance(stmt, cst.SimpleStatementLine) and stmt.body else stmt
    if isinstance(small, cst.Return):
        return isinstance(small.value, cst.Call | cst.Name | cst.Attribute | None)
    return isinstance(small, cst.Expr) and isinstance(small.value, cst.Call)


def _drop_comments(lines: Sequence[cst.EmptyLine]) -> list[cst.EmptyLine]:
    return [ln for ln in lines if ln.comment is None]


def stub_function(
    node: cst.FunctionDef, style: StubStyle, *, keep_docstring: bool
) -> cst.FunctionDef | None:
    """Replace the body of ``node`` per ``style``; ``delete`` returns ``None``.

    With ``keep_docstring`` false, the docstring and the comment lines directly above the
    function are removed too.
    """
    if style == "delete":
        return None
    stmts = _body_statements(node)
    doc = docstring_stmt(stmts) if keep_docstring else None
    stub: cst.BaseSmallStatement = (
        cst.Raise(exc=cst.Name("NotImplementedError")) if style == "raise" else cst.Pass()
    )
    new_body: list[cst.BaseStatement] = []
    if doc is not None:
        new_body.append(
            doc if isinstance(doc, cst.BaseStatement) else cst.SimpleStatementLine([doc])
        )
    new_body.append(cst.SimpleStatementLine([stub]))
    changes: dict[str, object] = {"body": cst.IndentedBlock(body=new_body)}
    if not keep_docstring:
        changes["leading_lines"] = _drop_comments(node.leading_lines)
    return node.with_changes(**changes)


def signature_stub(node: cst.FunctionDef) -> cst.FunctionDef:
    """Keep the signature and docstring, replace the implementation by ``...`` (black box)."""
    stmts = _body_statements(node)
    doc = docstring_stmt(stmts)
    new_body: list[cst.BaseStatement] = []
    if doc is not None:
        new_body.append(
            doc if isinstance(doc, cst.BaseStatement) else cst.SimpleStatementLine([doc])
        )
    new_body.append(cst.SimpleStatementLine([cst.Expr(cst.Ellipsis())]))
    return node.with_changes(body=cst.IndentedBlock(body=new_body))


class _FunctionRewriter(cst.CSTTransformer):
    def __init__(self, edits: Mapping[str, FunctionEdit]) -> None:
        self.edits = edits
        self.stack: list[str] = []
        self.applied: set[str] = set()

    def visit_ClassDef(self, node: cst.ClassDef) -> None:  # noqa: N802
        self.stack.append(node.name.value)

    def leave_ClassDef(  # noqa: N802
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef:
        self.stack.pop()
        body = updated_node.body
        if isinstance(body, cst.IndentedBlock) and not body.body:
            return updated_node.with_changes(
                body=body.with_changes(body=[cst.SimpleStatementLine([cst.Pass()])])
            )
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:  # noqa: N802
        self.stack.extend([node.name.value, "<locals>"])

    def leave_FunctionDef(  # noqa: N802
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef | cst.RemovalSentinel:
        qualname = ".".join(self.stack[:-1])
        del self.stack[-2:]
        edit = self.edits.get(qualname)
        if edit is None:
            return updated_node
        self.applied.add(qualname)
        result = edit(updated_node)
        return cst.RemoveFromParent() if result is None else result


def rewrite_functions(source: str, edits: Mapping[str, FunctionEdit], file: str = "") -> str:
    """Apply ``edits`` (qualname -> callback) to top-level functions and methods of ``source``.

    Nested functions are not addressable. Classes left without statements get a ``pass``.

    Raises:
        CstError: If a qualname is not found.
    """
    module = parse(source, file)
    rewriter = _FunctionRewriter(edits)
    new = module.visit(rewriter)
    missing = sorted(set(edits) - rewriter.applied)
    if missing:
        raise CstError(f"functions not found in {file or 'source'}: {', '.join(missing)}")
    return new.code


class _TestFilter(cst.CSTTransformer):
    """Removes test functions (top level or in ``Test*`` classes) for which ``drop`` is true."""

    def __init__(self, drop: Callable[[tuple[str, ...]], bool]) -> None:
        self.drop = drop
        self.stack: list[str] = []
        self.depth = 0

    def visit_ClassDef(self, node: cst.ClassDef) -> None:  # noqa: N802
        self.stack.append(node.name.value)

    def leave_ClassDef(  # noqa: N802
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef:
        self.stack.pop()
        body = updated_node.body
        if isinstance(body, cst.IndentedBlock) and not body.body:
            return updated_node.with_changes(
                body=body.with_changes(body=[cst.SimpleStatementLine([cst.Pass()])])
            )
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:  # noqa: N802
        return False  # never descend: nested functions are not tests

    def leave_FunctionDef(  # noqa: N802
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef | cst.RemovalSentinel:
        name = original_node.name.value
        path = (*self.stack, name)
        # pytest collects a unittest class's ``runTest`` as a test (pyparsing's Test01a).
        is_test = name.startswith("test") or (name == "runTest" and bool(self.stack))
        if is_test and self.drop(path):
            return cst.RemoveFromParent()
        return updated_node


def drop_tests(source: str, tests: Collection[tuple[str, ...]], file: str = "") -> str:
    """Remove the given test functions (``("test_x",)`` or ``("TestA", "test_x")``)."""
    wanted = set(tests)
    return parse(source, file).visit(_TestFilter(lambda p: p in wanted)).code


def keep_only_tests(source: str, tests: Collection[tuple[str, ...]], file: str = "") -> str:
    """Remove every test function except the given ones; fixtures and helpers stay."""
    wanted = set(tests)
    return parse(source, file).visit(_TestFilter(lambda p: p not in wanted)).code


def function_qualnames(module: cst.Module) -> list[str]:
    """Qualnames of all top-level functions and methods (nested functions excluded), sorted."""
    visitor = _Qualnames()
    module.visit(visitor)
    return sorted(q for q in visitor.found if "<locals>" not in q)


def signature_stubs(source: str, file: str = "") -> str:
    """``source`` with every function and method reduced to signature + docstring (black box)."""
    names = function_qualnames(parse(source, file))
    return rewrite_functions(source, dict.fromkeys(names, signature_stub), file)
