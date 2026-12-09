"""Deterministic semantics-preserving rewrites of functions.

Used where envloom needs *different text with the same behavior*:

- naturalization equivalence baselines and ``bugfix`` decoy units (code that looks suspicious but
  matches the docs, ``docs/05`` §2);
- the ``testwrite`` brittleness check (``docs/18`` §3 step 4): tests must still pass on a rewrite of
  the scope, which catches tests that depend on source text or local variable names.

Every rewrite is conservative: it only fires where Python's semantics guarantee equal behavior
for all values (no reliance on ``__ne__`` being the negation of ``__eq__``, on total orders, or on
evaluation order of side effects). Callers that need certainty still verify with tests.

Rewrites:

``invert_if``
    ``if c: A else: B`` becomes ``if not c: B else: A`` (``in``/``is`` flip exactly).
``mirror_compare``
    ``a < b`` becomes ``b > a`` when both operands are names, attributes of names or literals.
``rename_locals``
    Local variables (never parameters) get a consistent new name. Skipped in functions with
    nested scopes, ``global``/``nonlocal``, ``locals()``/``vars()``/``eval``/``exec``, or
    ``f"{x=}"`` (whose output contains the name).
"""

# libcst visitor methods are named after node types (visit_Name, leave_If, ...).
# ruff: noqa: N802

from collections.abc import Sequence
from dataclasses import dataclass, field

import libcst as cst

from envloom.mutation.operators import negate_expression

__all__ = ["REWRITES", "AppliedRewrite", "RewriteResult", "semantic_rewrite"]

#: Available rewrites, in the order they are applied.
REWRITES: tuple[str, ...] = ("invert_if", "mirror_compare", "rename_locals")

_MIRROR: dict[type[cst.BaseCompOp], type[cst.BaseCompOp]] = {
    cst.LessThan: cst.GreaterThan,
    cst.GreaterThan: cst.LessThan,
    cst.LessThanEqual: cst.GreaterThanEqual,
    cst.GreaterThanEqual: cst.LessThanEqual,
}
_INTROSPECTION = frozenset({"locals", "vars", "eval", "exec", "globals"})


@dataclass(frozen=True, slots=True)
class AppliedRewrite:
    """One rewrite applied to one function."""

    qualname: str
    rewrite: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class RewriteResult:
    """Outcome of :func:`semantic_rewrite`."""

    source: str
    """The rewritten module source (equal to the input if nothing applied)."""
    applied: tuple[AppliedRewrite, ...] = field(default_factory=tuple)

    @property
    def changed_qualnames(self) -> list[str]:
        """Sorted qualnames of functions whose text changed."""
        return sorted({a.qualname for a in self.applied})


def _simple_operand(expr: cst.BaseExpression) -> bool:
    if isinstance(expr, (cst.Name, cst.Integer, cst.Float, cst.SimpleString)):
        return True
    return isinstance(expr, cst.Attribute) and _simple_operand(expr.value)


class _FunctionFacts(cst.CSTVisitor):
    """Collects names and disqualifying constructs of one function body."""

    def __init__(self) -> None:
        super().__init__()
        self.assigned: set[str] = set()
        self.all_names: set[str] = set()
        self.unsafe = False
        self._depth = 0

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._depth += 1
        if self._depth > 1:
            self.unsafe = True
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        self._depth -= 1

    def visit_Lambda(self, node: cst.Lambda) -> None:
        self.unsafe = True

    def visit_ClassDef(self, node: cst.ClassDef) -> None:
        self.unsafe = True

    def visit_Global(self, node: cst.Global) -> None:
        self.unsafe = True

    def visit_Nonlocal(self, node: cst.Nonlocal) -> None:
        self.unsafe = True

    def visit_FormattedStringExpression(self, node: cst.FormattedStringExpression) -> None:
        if node.equal is not None:
            self.unsafe = True

    def visit_Call(self, node: cst.Call) -> None:
        if isinstance(node.func, cst.Name) and node.func.value in _INTROSPECTION:
            self.unsafe = True

    def visit_Name(self, node: cst.Name) -> None:
        self.all_names.add(node.value)

    def _targets(self, target: cst.BaseExpression) -> None:
        if isinstance(target, cst.Name):
            self.assigned.add(target.value)
        elif isinstance(target, (cst.Tuple, cst.List)):
            for el in target.elements:
                self._targets(el.value)
        elif isinstance(target, cst.StarredElement):
            self._targets(target.value)

    def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
        self._targets(node.target)

    def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
        self._targets(node.target)

    def visit_AugAssign(self, node: cst.AugAssign) -> None:
        self._targets(node.target)

    def visit_For(self, node: cst.For) -> None:
        self._targets(node.target)

    def visit_WithItem(self, node: cst.WithItem) -> None:
        if node.asname is not None:
            self._targets(node.asname.name)

    def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
        self._targets(node.target)


class _Renamer(cst.CSTTransformer):
    """Renames ``Name`` nodes, except attribute names and keyword-argument names."""

    def __init__(self, mapping: dict[str, str]) -> None:
        super().__init__()
        self.mapping = mapping

    def leave_Attribute(
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.Attribute:
        # ``obj.name``: only ``obj`` may be a local variable.
        return updated_node.with_changes(attr=original_node.attr)

    def leave_Arg(self, original_node: cst.Arg, updated_node: cst.Arg) -> cst.Arg:
        # Keep the keyword name (it belongs to the callee's signature).
        return updated_node.with_changes(keyword=original_node.keyword)

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:
        new = self.mapping.get(original_node.value)
        return updated_node.with_changes(value=new) if new else updated_node


class _Rewriter(cst.CSTTransformer):
    def __init__(
        self, rewrites: frozenset[str], qualnames: frozenset[str] | None, module_names: set[str]
    ) -> None:
        super().__init__()
        self.rewrites = rewrites
        self.qualnames = qualnames
        self.module_names = module_names
        self.applied: list[AppliedRewrite] = []
        self._stack: list[tuple[str, bool]] = []
        self._elifs: set[int] = set()

    def _qualname(self) -> str | None:
        if not any(is_fn for _, is_fn in self._stack):
            return None
        parts: list[str] = []
        for i, (name, is_fn) in enumerate(self._stack):
            parts.append(name)
            if is_fn and i < len(self._stack) - 1:
                parts.append("<locals>")
        return ".".join(parts)

    def _active(self) -> str | None:
        qualname = self._qualname()
        if qualname is None or (self.qualnames is not None and qualname not in self.qualnames):
            return None
        return qualname

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._stack.append((node.name.value, False))
        return True

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.ClassDef:
        self._stack.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._stack.append((node.name.value, True))
        return True

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        qualname = self._active()
        self._stack.pop()
        if qualname is None or "rename_locals" not in self.rewrites:
            return updated_node
        facts = _FunctionFacts()
        updated_node.visit(facts)
        params = {
            p.name.value
            for p in (
                *updated_node.params.posonly_params,
                *updated_node.params.params,
                *updated_node.params.kwonly_params,
            )
        }
        for star in (updated_node.params.star_arg, updated_node.params.star_kwarg):
            if isinstance(star, cst.Param):
                params.add(star.name.value)
        local = sorted(facts.assigned - params - {"_", "self", "cls"})
        if facts.unsafe or not local:
            return updated_node
        taken = self.module_names | facts.all_names
        mapping: dict[str, str] = {}
        for name in local:
            new = f"{name}_value"
            while new in taken:
                new = new + "_"
            taken.add(new)
            mapping[name] = new
        body = updated_node.body.visit(_Renamer(mapping))
        assert isinstance(body, cst.BaseSuite)
        self.applied.append(
            AppliedRewrite(
                qualname,
                "rename_locals",
                ", ".join(f"{k}->{v}" for k, v in mapping.items()),
            )
        )
        return updated_node.with_changes(body=body)

    def visit_If(self, node: cst.If) -> None:
        if isinstance(node.orelse, cst.If):
            self._elifs.add(id(node.orelse))

    def leave_If(self, original_node: cst.If, updated_node: cst.If) -> cst.If:
        qualname = self._active()
        if (
            qualname is None
            or "invert_if" not in self.rewrites
            or id(original_node) in self._elifs
            or not isinstance(updated_node.orelse, cst.Else)
            or not isinstance(updated_node.body, cst.IndentedBlock)
            or not isinstance(updated_node.orelse.body, cst.IndentedBlock)
        ):
            return updated_node
        self.applied.append(AppliedRewrite(qualname, "invert_if"))
        return updated_node.with_changes(
            test=negate_expression(updated_node.test, exact_only=True),
            body=updated_node.orelse.body,
            orelse=updated_node.orelse.with_changes(body=updated_node.body),
        )

    def leave_Comparison(
        self, original_node: cst.Comparison, updated_node: cst.Comparison
    ) -> cst.BaseExpression:
        qualname = self._active()
        if qualname is None or "mirror_compare" not in self.rewrites:
            return updated_node
        if len(updated_node.comparisons) != 1:
            return updated_node
        target = updated_node.comparisons[0]
        mirror = _MIRROR.get(type(target.operator))
        left, right = updated_node.left, target.comparator
        if mirror is None or not (_simple_operand(left) and _simple_operand(right)):
            return updated_node
        if not isinstance(left, cst.Name | cst.Attribute) and not isinstance(
            right, cst.Name | cst.Attribute
        ):
            return updated_node
        op = target.operator
        new_op = mirror(
            whitespace_before=getattr(op, "whitespace_before", cst.SimpleWhitespace(" ")),
            whitespace_after=getattr(op, "whitespace_after", cst.SimpleWhitespace(" ")),
        )  # type: ignore[call-arg]  # every BaseCompOp subclass accepts both
        self.applied.append(AppliedRewrite(qualname, "mirror_compare"))
        return updated_node.with_changes(
            left=right.with_changes(lpar=left.lpar, rpar=left.rpar),
            comparisons=[
                target.with_changes(
                    operator=new_op, comparator=left.with_changes(lpar=right.lpar, rpar=right.rpar)
                )
            ],
        )


class _ModuleNames(cst.CSTVisitor):
    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def visit_Name(self, node: cst.Name) -> None:
        self.names.add(node.value)


def semantic_rewrite(
    source: str,
    *,
    qualnames: Sequence[str] | None = None,
    rewrites: Sequence[str] = REWRITES,
) -> RewriteResult:
    """Rewrite functions in ``source`` without changing their behavior.

    Deterministic: the same input always gives the same output. Formatting outside rewritten
    nodes is preserved.

    Args:
        source: Module source text.
        qualnames: Only rewrite these functions (``Class.method``, ``outer.<locals>.inner``);
            ``None`` rewrites every function.
        rewrites: Which rewrites to apply (subset of :data:`REWRITES`).

    Returns:
        The rewritten source and the list of applied rewrites (empty if nothing applied).

    Raises:
        ValueError: For unknown rewrite names.
    """
    unknown = sorted(set(rewrites) - set(REWRITES))
    if unknown:
        raise ValueError(f"unknown rewrites: {unknown} (known: {list(REWRITES)})")
    module = cst.parse_module(source)
    names = _ModuleNames()
    module.visit(names)
    rewriter = _Rewriter(
        frozenset(rewrites), frozenset(qualnames) if qualnames is not None else None, names.names
    )
    new_module = module.visit(rewriter)
    if new_module.code == source:
        return RewriteResult(source=source)
    return RewriteResult(source=new_module.code, applied=tuple(rewriter.applied))
