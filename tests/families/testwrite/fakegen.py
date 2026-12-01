"""A tiny deterministic text-substitution mutant generator for tests (stands in for libcst ops)."""

import ast
import hashlib
from collections.abc import Sequence

import numpy as np

from envloom.mutation.base import Mutant

#: (operator, old, new) substitutions applied to single lines.
SUBSTITUTIONS: tuple[tuple[str, str, str], ...] = (
    ("cmp_swap", " < ", " <= "),
    ("cmp_swap", " > ", " >= "),
    ("cmp_swap", " >= ", " > "),
    ("cmp_swap", " <= ", " < "),
    ("negate_cond", "== 0", "!= 0"),
    ("wrong_return", "return False", "return True"),
    ("off_by_one", "+= 1", "+= 2"),
    ("off_by_one", "- len(suffix)", "- len(suffix) + 1"),
    ("const_change", "total = 0.0", "total = 1.0"),
    ("const_change", "total = 0\n", "total = 1\n"),
)


def _functions(source: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                out[prefix + node.name] = (node.lineno, node.end_lineno or node.lineno)
            elif isinstance(node, ast.ClassDef):
                walk(node.body, prefix + node.name + ".")

    walk(ast.parse(source).body, "")
    return out


class FakeMutantGenerator:
    """Implements ``MutantGenerator`` with line-level text substitutions."""

    def generate(
        self,
        source: str,
        file: str,
        *,
        operators: Sequence[str],
        rng: np.random.Generator,
        qualnames: Sequence[str] | None = None,
    ) -> list[Mutant]:
        lines = source.splitlines(keepends=True)
        out = []
        for qualname, (start, end) in sorted(_functions(source).items()):
            if qualnames is not None and qualname not in qualnames:
                continue
            for lineno in range(start + 1, end + 1):
                line = lines[lineno - 1]
                for op, old, new in SUBSTITUTIONS:
                    if op not in operators or old not in line:
                        continue
                    repl = line.replace(old, new, 1)
                    digest = hashlib.sha256(f"{file}:{lineno}:{op}:{repl}".encode()).hexdigest()
                    out.append(
                        Mutant(
                            mutant_id=f"m-{digest[:12]}",
                            file=file,
                            qualname=qualname,
                            operator=op,
                            line_start=lineno,
                            line_end=lineno,
                            original=line,
                            replacement=repl,
                        )
                    )
        return sorted(out, key=lambda m: (m.line_start, m.operator, m.mutant_id))
