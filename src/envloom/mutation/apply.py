"""Applying mutants to sources and repository copies, plus small text helpers.

All functions are pure text operations: they never import or execute repository code.
"""

import ast
import difflib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path

from envloom.mutation.base import Mutant, MutationApplyError, apply_mutant

__all__ = [
    "apply_mutants",
    "apply_mutants_to_dir",
    "function_span",
    "replace_function",
    "unified_diff",
]


def apply_mutants(source: str, mutants: Iterable[Mutant]) -> str:
    """Apply several mutants of one file to ``source``.

    Mutants are applied bottom-up so line numbers stay valid; they must not overlap.

    Raises:
        MutationApplyError: If mutants overlap, target different files, or do not apply.
    """
    ordered = sorted(mutants, key=lambda m: m.line_start, reverse=True)
    if len({m.file for m in ordered}) > 1:
        raise MutationApplyError("apply_mutants() takes mutants of a single file")
    for upper, lower in pairwise(ordered):
        if lower.line_end >= upper.line_start:
            raise MutationApplyError(
                f"mutants {lower.mutant_id} and {upper.mutant_id} overlap in {upper.file}"
            )
    for mutant in ordered:
        source = apply_mutant(source, mutant)
    return source


def apply_mutants_to_dir(root: Path, mutants: Sequence[Mutant]) -> list[str]:
    """Apply mutants in place to the files under ``root`` (a writable repository copy).

    Returns:
        Sorted relative paths of the modified files.
    """
    by_file: dict[str, list[Mutant]] = defaultdict(list)
    for mutant in mutants:
        by_file[mutant.file].append(mutant)
    for file in sorted(by_file):
        path = root / file
        path.write_text(apply_mutants(path.read_text(encoding="utf-8"), by_file[file]), "utf-8")
    return sorted(by_file)


def unified_diff(old: str, new: str, path: str) -> str:
    """A ``git apply``-compatible unified diff of one file (``a/<path>`` → ``b/<path>``)."""
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    )
    out = []
    for line in lines:
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def function_span(source: str, qualname: str) -> tuple[int, int] | None:
    """1-based inclusive line span of function ``qualname`` (decorators included), or ``None``.

    Qualnames follow Python's ``__qualname__`` (``Class.method``, ``outer.<locals>.inner``).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    parts = [p for p in qualname.split(".") if p != "<locals>"]
    nodes: list[ast.stmt] = list(tree.body)
    found: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for i, part in enumerate(parts):
        match = next(
            (
                n
                for n in nodes
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == part
            ),
            None,
        )
        if match is None:
            return None
        if i == len(parts) - 1:
            if isinstance(match, ast.ClassDef):
                return None
            found = match
        nodes = list(match.body)
    assert found is not None
    first = min([found.lineno, *(d.lineno for d in found.decorator_list)])
    return first, found.end_lineno or found.lineno


def replace_function(source: str, qualname: str, new_text: str) -> str:
    """Replace the full text of function ``qualname`` (decorators included) by ``new_text``.

    Raises:
        MutationApplyError: If the function cannot be found.
    """
    span = function_span(source, qualname)
    if span is None:
        raise MutationApplyError(f"function {qualname!r} not found")
    lines = source.splitlines(keepends=True)
    if not new_text.endswith("\n"):
        new_text += "\n"
    return "".join([*lines[: span[0] - 1], new_text, *lines[span[1] :]])
