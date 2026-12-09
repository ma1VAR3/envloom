"""libcst mutation operators (``docs/05`` §1.1) and the default :class:`MutantGenerator`.

Each operator proposes small syntactic changes inside one function body. The generator renders
every proposal with libcst (which preserves formatting and comments), takes the minimal changed
line range as the mutant, checks that the result still parses, and returns content-hashed,
de-duplicated mutants in a stable order.

Mutations never touch docstrings, decorators or annotations, and never code outside functions
(class bodies or module level), because those change import-time behavior rather than a
function's documented behavior.
"""

# libcst visitor methods are named after node types (visit_Name, leave_If, ...).
# ruff: noqa: N802

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import libcst as cst
import numpy as np

from envloom.ids import canonical_json, sha256_hex
from envloom.mutation.base import Mutant

__all__ = ["MISSING_BEHAVIOR_OPERATORS", "OPERATORS", "LibcstMutantGenerator", "make_mutant_id"]

#: The default operator set (``docs/12`` ``families.bugfix.operators``), in canonical order.
OPERATORS: tuple[str, ...] = (
    "cmp_swap",
    "bool_swap",
    "off_by_one",
    "const_change",
    "negate_cond",
    "drop_branch",
    "drop_stmt",
    "swap_args",
    "exc_change",
    "wrong_return",
    "iter_change",
    "fmt_change",
)

#: Operators that remove behavior instead of altering it (a difficulty feature, ``docs/05`` §6).
MISSING_BEHAVIOR_OPERATORS: frozenset[str] = frozenset({"drop_branch", "drop_stmt"})

_CMP_SWAP: dict[type[cst.BaseCompOp], type[cst.BaseCompOp]] = {
    cst.LessThan: cst.LessThanEqual,
    cst.LessThanEqual: cst.LessThan,
    cst.GreaterThan: cst.GreaterThanEqual,
    cst.GreaterThanEqual: cst.GreaterThan,
    cst.Equal: cst.NotEqual,
    cst.NotEqual: cst.Equal,
    cst.In: cst.NotIn,
    cst.NotIn: cst.In,
    cst.Is: cst.IsNot,
    cst.IsNot: cst.Is,
}

#: Comparisons whose negation is exactly the flipped operator (language-defined).
_EXACT_NEGATION: dict[type[cst.BaseCompOp], type[cst.BaseCompOp]] = {
    cst.In: cst.NotIn,
    cst.NotIn: cst.In,
    cst.Is: cst.IsNot,
    cst.IsNot: cst.Is,
    cst.Equal: cst.NotEqual,
    cst.NotEqual: cst.Equal,
}

_EXC_SWAP: dict[str, str] = {
    "ValueError": "TypeError",
    "TypeError": "ValueError",
    "KeyError": "IndexError",
    "IndexError": "KeyError",
    "LookupError": "ValueError",
    "OverflowError": "ValueError",
    "ZeroDivisionError": "ValueError",
    "RuntimeError": "ValueError",
    "AttributeError": "KeyError",
    "NotImplementedError": "RuntimeError",
    "FileNotFoundError": "OSError",
    "PermissionError": "OSError",
}

_METHOD_SWAP: dict[str, str] = {
    "strip": "rstrip",
    "lstrip": "strip",
    "rstrip": "strip",
    "lower": "upper",
    "upper": "lower",
    "casefold": "upper",
    "startswith": "endswith",
    "endswith": "startswith",
    "ljust": "rjust",
    "rjust": "ljust",
    "capitalize": "title",
    "title": "capitalize",
    "find": "rfind",
    "rfind": "find",
    "index": "rindex",
    "rindex": "index",
    "split": "rsplit",
    "rsplit": "split",
}

_CHAR_SWAP: dict[str, str] = {
    "-": "_",
    "_": "-",
    ",": ";",
    ";": ",",
    ":": "=",
    "=": ":",
    "/": "|",
    "|": "/",
    ".": ",",
    " ": "",
    "\n": " ",
    "...": "..",
}

_COMMUTATIVE_CALLS: frozenset[str] = frozenset({"max", "min", "print", "set", "frozenset"})
_REVERSIBLE_CALLS: frozenset[str] = frozenset({"range", "list", "tuple", "sorted"})


def make_mutant_id(
    file: str, qualname: str, operator: str, line_start: int, original: str, replacement: str
) -> str:
    """Content hash of a mutant: ``m-<sha12>`` over its location and text."""
    body = {
        "file": file,
        "qualname": qualname,
        "operator": operator,
        "line_start": line_start,
        "original": original,
        "replacement": replacement,
    }
    return f"m-{sha256_hex(canonical_json(body))[:12]}"


@dataclass(frozen=True, slots=True)
class _Site:
    """One proposed change: replace ``old`` by ``new`` (or remove it)."""

    operator: str
    qualname: str
    old: cst.CSTNode
    new: cst.CSTNode | cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseStatement]
    description: str


@dataclass(slots=True)
class _Scope:
    name: str
    is_function: bool
    params: tuple[str, ...] = ()


def _code(node: cst.CSTNode) -> str:
    return cst.Module(body=[]).code_for_node(node)


def _is_docstring(stmt: cst.BaseStatement | cst.BaseSmallStatement) -> bool:
    if not isinstance(stmt, cst.SimpleStatementLine) or len(stmt.body) != 1:
        return False
    small = stmt.body[0]
    return isinstance(small, cst.Expr) and isinstance(
        small.value, (cst.SimpleString, cst.ConcatenatedString)
    )


def _needs_parens(expr: cst.BaseExpression) -> bool:
    """Whether ``expr`` must be parenthesized as the operand of ``not`` or ``+ 1``."""
    if expr.lpar:
        return False
    return isinstance(
        expr,
        (cst.BooleanOperation, cst.IfExp, cst.Lambda, cst.NamedExpr, cst.Comparison),
    )


def _paren(expr: cst.BaseExpression) -> cst.BaseExpression:
    return expr.with_changes(lpar=[cst.LeftParen()], rpar=[cst.RightParen()])


def negate_expression(expr: cst.BaseExpression, *, exact_only: bool = False) -> cst.BaseExpression:
    """Return a natural-looking negation of a condition.

    ``not x`` becomes ``x``; single comparisons with a language-defined negation flip their
    operator; everything else is wrapped in ``not``. With ``exact_only``, ``==``/``!=`` are not
    flipped (objects may define ``__ne__`` inconsistently), which keeps rewrites
    semantics-preserving.
    """
    if isinstance(expr, cst.UnaryOperation) and isinstance(expr.operator, cst.Not):
        inner = expr.expression
        return inner
    if isinstance(expr, cst.Comparison) and len(expr.comparisons) == 1 and not expr.lpar:
        target = expr.comparisons[0]
        flip = _EXACT_NEGATION.get(type(target.operator))
        if flip is not None and not (exact_only and flip in (cst.Equal, cst.NotEqual)):
            return expr.with_changes(
                comparisons=[target.with_changes(operator=_make_op(flip, target.operator))]
            )
    operand = _paren(expr) if _needs_parens(expr) else expr
    return cst.UnaryOperation(operator=cst.Not(), expression=operand)


def _make_op(kind: type[cst.BaseCompOp], like: cst.BaseCompOp) -> cst.BaseCompOp:
    """Instantiate comparison operator ``kind`` keeping the whitespace of ``like``."""
    before = getattr(like, "whitespace_before", cst.SimpleWhitespace(" "))
    after = getattr(like, "whitespace_after", cst.SimpleWhitespace(" "))
    return kind(whitespace_before=before, whitespace_after=after)  # type: ignore[call-arg]  # every BaseCompOp subclass accepts both


def _shift(expr: cst.BaseExpression, delta: int) -> cst.BaseExpression:
    """``expr + delta`` (literal arithmetic for integer literals)."""
    if isinstance(expr, cst.Integer):
        value = expr.evaluated_value + delta
        if value < 0:
            return cst.UnaryOperation(operator=cst.Minus(), expression=cst.Integer(str(-value)))
        return expr.with_changes(value=str(value))
    left = (
        _paren(expr)
        if not isinstance(
            expr, (cst.Name, cst.Attribute, cst.Call, cst.Subscript, cst.BinaryOperation)
        )
        or (
            isinstance(expr, cst.BinaryOperation)
            and not isinstance(
                expr.operator,
                (cst.Add, cst.Subtract, cst.Multiply, cst.Divide, cst.FloorDivide, cst.Modulo),
            )
        )
        else expr
    )
    op: cst.BaseBinaryOp = cst.Add() if delta > 0 else cst.Subtract()
    return cst.BinaryOperation(left=left, operator=op, right=cst.Integer(str(abs(delta))))


def _call_name(call: cst.Call) -> str | None:
    return call.func.value if isinstance(call.func, cst.Name) else None


def _positional(call: cst.Call) -> list[cst.Arg] | None:
    """Positional arguments of ``call``, or ``None`` if it uses keywords or stars."""
    if any(a.keyword is not None or a.star for a in call.args):
        return None
    return list(call.args)


class _SiteCollector(cst.CSTVisitor):
    """Collects mutation sites inside function bodies."""

    def __init__(self, operators: frozenset[str], qualnames: frozenset[str] | None) -> None:
        super().__init__()
        self.operators = operators
        self.qualnames = qualnames
        self.sites: list[_Site] = []
        self._stack: list[_Scope] = []
        self._skip: set[int] = set()
        self._elifs: set[int] = set()
        self._range_args: set[int] = set()

    # --- scope tracking ---
    def _qualname(self) -> str | None:
        func = next(
            (i for i in range(len(self._stack) - 1, -1, -1) if self._stack[i].is_function), None
        )
        if func is None:
            return None
        parts: list[str] = []
        for i, scope in enumerate(self._stack):
            parts.append(scope.name)
            if scope.is_function and i < len(self._stack) - 1:
                parts.append("<locals>")
        return ".".join(parts)

    def _current(self) -> tuple[str, _Scope] | None:
        qualname = self._qualname()
        if qualname is None or (self.qualnames is not None and qualname not in self.qualnames):
            return None
        scope = next(s for s in reversed(self._stack) if s.is_function)
        return qualname, scope

    def _add(
        self,
        operator: str,
        old: cst.CSTNode,
        new: cst.CSTNode | cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseStatement],
        description: str,
    ) -> None:
        if operator not in self.operators:
            return
        current = self._current()
        if current is None:
            return
        self.sites.append(_Site(operator, current[0], old, new, description))

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._stack.append(_Scope(node.name.value, is_function=False))
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
        self._stack.pop()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        params = tuple(p.name.value for p in (*node.params.posonly_params, *node.params.params))
        if self._stack and not self._stack[-1].is_function and params[:1] in (("self",), ("cls",)):
            params = params[1:]
        self._stack.append(_Scope(node.name.value, is_function=True, params=params))
        body = node.body
        if isinstance(body, cst.IndentedBlock) and body.body and _is_docstring(body.body[0]):
            self._skip.add(id(body.body[0]))
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        self._stack.pop()

    def visit_Decorator(self, node: cst.Decorator) -> bool:
        return False

    def visit_Annotation(self, node: cst.Annotation) -> bool:
        return False

    def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool:
        if id(node) in self._skip:
            return False
        self._drop_stmt(node)
        return True

    # --- operators ---
    def visit_Comparison(self, node: cst.Comparison) -> None:
        for i, target in enumerate(node.comparisons):
            swap = _CMP_SWAP.get(type(target.operator))
            if swap is None:
                continue
            new_targets = list(node.comparisons)
            new_targets[i] = target.with_changes(operator=_make_op(swap, target.operator))
            self._add(
                "cmp_swap",
                node,
                node.with_changes(comparisons=new_targets),
                f"comparison {type(target.operator).__name__} -> {swap.__name__}",
            )

    def visit_BooleanOperation(self, node: cst.BooleanOperation) -> None:
        op = node.operator
        new_op: cst.BaseBooleanOp = (
            cst.Or(whitespace_before=op.whitespace_before, whitespace_after=op.whitespace_after)
            if isinstance(op, cst.And)
            else cst.And(
                whitespace_before=op.whitespace_before, whitespace_after=op.whitespace_after
            )
        )
        self._add("bool_swap", node, node.with_changes(operator=new_op), "boolean and/or swap")

    def visit_Name(self, node: cst.Name) -> None:
        if node.value in ("True", "False"):
            flipped = "False" if node.value == "True" else "True"
            self._add(
                "bool_swap", node, node.with_changes(value=flipped), f"{node.value} -> {flipped}"
            )

    def visit_Slice(self, node: cst.Slice) -> None:
        for field in ("lower", "upper"):
            expr = getattr(node, field)
            if isinstance(expr, cst.BaseExpression):
                for delta in (1, -1):
                    if isinstance(expr, cst.Integer) and expr.evaluated_value + delta < 0:
                        continue
                    self._add(
                        "off_by_one",
                        node,
                        node.with_changes(**{field: _shift(expr, delta)}),
                        f"slice {field} bound {delta:+d}",
                    )

    def visit_Call(self, node: cst.Call) -> None:
        name = _call_name(node)
        args = _positional(node)
        if name == "range" and args:
            for i, arg in enumerate(args):
                self._range_args.add(id(arg.value))
                for delta in (1, -1):
                    if isinstance(arg.value, cst.Integer) and arg.value.evaluated_value + delta < 0:
                        continue
                    new_args = list(args)
                    new_args[i] = arg.with_changes(value=_shift(arg.value, delta))
                    self._add(
                        "off_by_one",
                        node,
                        node.with_changes(args=new_args),
                        f"range argument {i} {delta:+d}",
                    )
        if args and len(args) >= 2 and name not in _COMMUTATIVE_CALLS:
            for i in range(len(args) - 1):
                a, b = args[i], args[i + 1]
                if _code(a.value) == _code(b.value):
                    continue
                new_args = list(args)
                new_args[i] = a.with_changes(value=b.value)
                new_args[i + 1] = b.with_changes(value=a.value)
                self._add(
                    "swap_args",
                    node,
                    node.with_changes(args=new_args),
                    f"swap arguments {i}, {i + 1}",
                )
        if isinstance(node.func, cst.Attribute) and node.func.attr.value in _METHOD_SWAP:
            new_attr = _METHOD_SWAP[node.func.attr.value]
            self._add(
                "fmt_change",
                node,
                node.with_changes(func=node.func.with_changes(attr=cst.Name(new_attr))),
                f".{node.func.attr.value}() -> .{new_attr}()",
            )

    def visit_Integer(self, node: cst.Integer) -> None:
        value = node.evaluated_value
        new = 0 if value == 1 else value + 1
        self._add("const_change", node, node.with_changes(value=str(new)), f"{value} -> {new}")

    def visit_Float(self, node: cst.Float) -> None:
        value = node.evaluated_value
        new = 1.0 if value == 0.0 else value * 2
        self._add("const_change", node, node.with_changes(value=repr(new)), f"{value} -> {new}")

    def visit_Param(self, node: cst.Param) -> None:
        default = node.default
        if isinstance(default, cst.SimpleString) and default.evaluated_value:
            prefix = default.prefix
            quote = default.quote
            self._add(
                "const_change",
                default,
                default.with_changes(value=f"{prefix}{quote}{quote}"),
                "default string -> empty",
            )

    def visit_SimpleString(self, node: cst.SimpleString) -> None:
        try:
            value = node.evaluated_value
        except Exception:  # exotic literal (e.g. bytes escapes); not a format site
            return
        if not isinstance(value, str) or "b" in node.prefix.lower() or "r" in node.prefix.lower():
            return
        swap = _CHAR_SWAP.get(value)
        if swap is None:
            return
        self._add(
            "fmt_change",
            node,
            node.with_changes(
                value=f"{node.prefix}{node.quote}{_escape(swap, node.quote)}{node.quote}"
            ),
            f"string {value!r} -> {swap!r}",
        )

    def visit_If(self, node: cst.If) -> None:
        if isinstance(node.orelse, cst.If):
            self._elifs.add(id(node.orelse))
        self._add(
            "negate_cond", node, node.with_changes(test=negate_expression(node.test)), "negate if"
        )
        if id(node) in self._elifs:
            return
        replacement: cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseStatement] | cst.If
        if node.orelse is None:
            replacement = cst.RemoveFromParent()
        elif isinstance(node.orelse, cst.If):
            replacement = node.orelse.with_changes(leading_lines=node.leading_lines)
        else:
            replacement = cst.FlattenSentinel(_block_statements(node.orelse.body))
        self._add("drop_branch", node, replacement, "drop if-branch")

    def visit_While(self, node: cst.While) -> None:
        self._add(
            "negate_cond",
            node,
            node.with_changes(test=negate_expression(node.test)),
            "negate while",
        )

    def visit_IfExp(self, node: cst.IfExp) -> None:
        self._add(
            "negate_cond",
            node,
            node.with_changes(test=negate_expression(node.test)),
            "negate conditional expression",
        )

    def _drop_stmt(self, node: cst.SimpleStatementLine) -> None:
        if len(node.body) != 1:
            return
        small = node.body[0]
        droppable = (
            (isinstance(small, cst.Expr) and isinstance(small.value, (cst.Call, cst.Await)))
            or isinstance(small, (cst.AugAssign, cst.Del))
            or (
                isinstance(small, cst.Assign)
                and all(isinstance(t.target, (cst.Attribute, cst.Subscript)) for t in small.targets)
            )
        )
        if droppable:
            self._add("drop_stmt", node, cst.RemoveFromParent(), "drop statement")

    def visit_Raise(self, node: cst.Raise) -> None:
        exc = node.exc
        target: cst.Name | None = None
        if isinstance(exc, cst.Call) and isinstance(exc.func, cst.Name):
            target = exc.func
        elif isinstance(exc, cst.Name):
            target = exc
        if target is not None and target.value in _EXC_SWAP:
            new_name = _EXC_SWAP[target.value]
            new_exc: cst.BaseExpression = (
                exc.with_changes(func=cst.Name(new_name))
                if isinstance(exc, cst.Call)
                else cst.Name(new_name)
            )
            self._add(
                "exc_change",
                node,
                node.with_changes(exc=new_exc),
                f"raise {target.value} -> {new_name}",
            )

    def visit_ExceptHandler(self, node: cst.ExceptHandler) -> None:
        body = node.body
        if isinstance(body, cst.IndentedBlock) and len(body.body) == 1:
            stmt = body.body[0]
            if (
                isinstance(stmt, cst.SimpleStatementLine)
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], cst.Raise)
                and stmt.body[0].exc is None
            ):
                new_stmt = stmt.with_changes(body=[cst.Pass()])
                self._add("exc_change", stmt, new_stmt, "swallow re-raised exception")

    def visit_Return(self, node: cst.Return) -> None:
        value = node.value
        if value is None:
            return
        if isinstance(value, cst.IfExp):
            for branch in (value.body, value.orelse):
                self._add(
                    "wrong_return", node, node.with_changes(value=branch), "return one branch"
                )
            return
        current = self._current()
        if current is None or not current[1].params:
            return
        first = current[1].params[0]
        if isinstance(value, (cst.Name, cst.SimpleString, cst.Integer, cst.Float)):
            return
        self._add(
            "wrong_return",
            node,
            node.with_changes(value=cst.Name(first)),
            f"return input {first!r} instead of result",
        )

    def visit_For(self, node: cst.For) -> None:
        new_iter = _iter_change(node.iter)
        if new_iter is not None:
            self._add(
                "iter_change", node, node.with_changes(iter=new_iter), "change iteration order"
            )

    def visit_CompFor(self, node: cst.CompFor) -> None:
        new_iter = _iter_change(node.iter)
        if new_iter is not None:
            self._add(
                "iter_change", node, node.with_changes(iter=new_iter), "change comprehension order"
            )

    def visit_Break(self, node: cst.Break) -> None:
        self._add("iter_change", node, cst.Continue(semicolon=node.semicolon), "break -> continue")

    def visit_Continue(self, node: cst.Continue) -> None:
        self._add("iter_change", node, cst.Break(semicolon=node.semicolon), "continue -> break")


def _escape(text: str, quote: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace(quote[0], "\\" + quote[0])


def _block_statements(block: cst.BaseSuite) -> list[cst.BaseStatement]:
    if isinstance(block, cst.IndentedBlock):
        return list(block.body)
    assert isinstance(block, cst.SimpleStatementSuite)
    return [cst.SimpleStatementLine(body=block.body)]


def _iter_change(expr: cst.BaseExpression) -> cst.BaseExpression | None:
    if isinstance(expr, cst.Call):
        name = _call_name(expr)
        args = _positional(expr)
        if name in ("sorted", "reversed") and args is not None and len(args) == 1:
            return args[0].value
        if name not in _REVERSIBLE_CALLS:
            return None
    elif not isinstance(expr, (cst.Name, cst.Attribute, cst.Subscript)):
        return None
    return cst.Call(func=cst.Name("reversed"), args=[cst.Arg(value=expr)])


def _changed_region(old: list[str], new: list[str]) -> tuple[int, int, int] | None:
    """Minimal differing line region: ``(start, old_end, new_end)`` as 0-based slice bounds."""
    if old == new:
        return None
    start = 0
    limit = min(len(old), len(new))
    while start < limit and old[start] == new[start]:
        start += 1
    old_end, new_end = len(old), len(new)
    while old_end > start and new_end > start and old[old_end - 1] == new[new_end - 1]:
        old_end -= 1
        new_end -= 1
    if old_end == start:
        # Pure insertion: widen by one line so ``original`` is never empty.
        if start > 0:
            start -= 1
        else:
            old_end += 1
            new_end += 1
    return start, old_end, new_end


class LibcstMutantGenerator:
    """Default :class:`~envloom.mutation.MutantGenerator` built on libcst.

    Stateless and safe to share. Operators are listed in :data:`OPERATORS`.
    """

    def generate(
        self,
        source: str,
        file: str,
        *,
        operators: Sequence[str],
        rng: np.random.Generator,
        qualnames: Sequence[str] | None = None,
    ) -> list[Mutant]:
        """All candidate mutants of ``source``.

        Args:
            source: Python source text of ``file``.
            file: Repository-relative POSIX path recorded in each mutant.
            operators: Operator names to apply (unknown names raise ``ValueError``).
            rng: Unused for enumeration (kept for the protocol; output is fully deterministic).
            qualnames: Restrict to these function qualnames (``Class.method``,
                ``outer.<locals>.inner``).

        Returns:
            Mutants sorted by ``(line_start, operator, mutant_id)``, de-duplicated by content.
        """
        del rng  # enumeration is exhaustive and deterministic
        unknown = sorted(set(operators) - set(OPERATORS))
        if unknown:
            raise ValueError(f"unknown mutation operators: {unknown} (known: {list(OPERATORS)})")
        module = cst.parse_module(source)
        collector = _SiteCollector(
            frozenset(operators), frozenset(qualnames) if qualnames is not None else None
        )
        module.visit(collector)
        old_lines = source.splitlines(keepends=True)
        spans = _function_spans(source)
        by_key: dict[tuple[int, int, str, str], Mutant] = {}
        for site in collector.sites:
            try:
                # deep_replace also accepts removal/flatten sentinels at statement positions.
                replaced = module.deep_replace(site.old, cast(cst.CSTNode, site.new))
                new_code = cast(cst.Module, replaced).code
            except (
                Exception
            ):  # libcst rejects some replacements (e.g. invalid position); skip the site
                continue
            region = _changed_region(old_lines, new_code.splitlines(keepends=True))
            if region is None:
                continue
            start, old_end, new_end = region
            span = spans.get(site.qualname)
            if span is None or start + 1 < span[0] or old_end > span[1]:
                continue
            try:
                ast.parse(new_code)
            except SyntaxError:
                continue
            new_lines = new_code.splitlines(keepends=True)
            original = "".join(old_lines[start:old_end])
            replacement = "".join(new_lines[start:new_end])
            mutant = Mutant(
                mutant_id=make_mutant_id(
                    file, site.qualname, site.operator, start + 1, original, replacement
                ),
                file=file,
                qualname=site.qualname,
                operator=site.operator,
                line_start=start + 1,
                line_end=old_end,
                original=original,
                replacement=replacement,
                description=site.description,
            )
            key = (mutant.line_start, mutant.line_end, original, replacement)
            kept = by_key.get(key)
            if kept is None or mutant.operator < kept.operator:
                by_key[key] = mutant
        return sorted(by_key.values(), key=lambda m: (m.line_start, m.operator, m.mutant_id))


def _function_spans(source: str) -> dict[str, tuple[int, int]]:
    """Map qualname -> (first line incl. decorators, last line) for every function."""
    spans: dict[str, tuple[int, int]] = {}

    def walk(node: ast.AST, prefix: str, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if isinstance(child, ast.ClassDef):
                    walk(child, f"{name}.", False)
                else:
                    first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    spans[name] = (first, child.end_lineno or child.lineno)
                    walk(child, f"{name}.<locals>.", True)
            else:
                walk(child, prefix, in_function)

    walk(ast.parse(source), "", False)
    return spans
