"""Tests for the libcst mutant generator."""

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from envloom.mutation import (
    OPERATORS,
    LibcstMutantGenerator,
    MutantGenerator,
    apply_mutant,
    make_mutant_id,
)

MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib" / "src" / "minilib"

SAMPLE = '''"""Module docstring with 1 and True."""

LIMIT = 3


def scan(items, key, default=0, sep="-"):
    """Docstring 5 < 6."""
    total = 0.0
    for i in range(1, len(items)):
        if items[i] == key and i > 2:
            break
        elif items[i] is None:
            continue
        else:
            total += i
    out = sep.join(str(x) for x in sorted(items))
    while total < 10:
        total = total * 2
    try:
        value = items[1:LIMIT]
    except IndexError:
        raise
    if not items:
        raise ValueError("empty")
    self_check(items, key)
    return out.strip() if total else key.lower()


class Box:
    size = 4

    def get(self, data, flag=True):
        self.data = data
        return data[:2] + [flag]
'''


def _gen(source: str, **kwargs: object) -> list:  # type: ignore[type-arg]
    return LibcstMutantGenerator().generate(
        source,
        "pkg/mod.py",
        operators=OPERATORS,
        rng=np.random.default_rng(0),
        **kwargs,  # type: ignore[arg-type]
    )


def test_generator_satisfies_protocol() -> None:
    assert isinstance(LibcstMutantGenerator(), MutantGenerator)


def test_every_operator_fires_on_sample() -> None:
    ops = Counter(m.operator for m in _gen(SAMPLE))
    assert set(ops) == set(OPERATORS), set(OPERATORS) - set(ops)


def test_mutants_apply_parse_and_change_one_function() -> None:
    for m in _gen(SAMPLE):
        new = apply_mutant(SAMPLE, m)
        assert new != SAMPLE
        ast.parse(new)
        assert m.qualname in {"scan", "Box.get"}
        assert m.mutant_id == make_mutant_id(
            m.file, m.qualname, m.operator, m.line_start, m.original, m.replacement
        )


def test_docstrings_module_and_class_level_untouched() -> None:
    for m in _gen(SAMPLE):
        assert "Docstring" not in m.original
        assert "LIMIT = 3" not in m.original
        assert "size = 4" not in m.original


def test_output_sorted_unique_and_deterministic() -> None:
    first = _gen(SAMPLE)
    second = _gen(SAMPLE)
    assert first == second
    keys = [(m.line_start, m.operator, m.mutant_id) for m in first]
    assert keys == sorted(keys)
    contents = [(m.line_start, m.line_end, m.original, m.replacement) for m in first]
    assert len(contents) == len(set(contents))


def test_qualname_filter() -> None:
    only = _gen(SAMPLE, qualnames=["Box.get"])
    assert only and {m.qualname for m in only} == {"Box.get"}


def test_unknown_operator_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        LibcstMutantGenerator().generate(
            SAMPLE, "x.py", operators=["nope"], rng=np.random.default_rng(0)
        )


def test_nested_function_qualname() -> None:
    src = "def outer(a):\n    def inner(b):\n        return b < 1\n    return inner(a)\n"
    names = {m.qualname for m in _gen(src)}
    assert "outer.<locals>.inner" in names


def test_drop_branch_variants() -> None:
    src = (
        "def f(x):\n"
        "    if x:\n"
        "        y = 1\n"
        "    elif x is None:\n"
        "        y = 2\n"
        "    else:\n"
        "        y = 3\n"
        "    return y\n"
    )
    drops = [m for m in _gen(src) if m.operator == "drop_branch"]
    assert len(drops) == 1
    assert "if x is None" in drops[0].replacement


def test_minilib_has_mutants_for_every_function() -> None:
    gen = LibcstMutantGenerator()
    names = set()
    for path in sorted(MINILIB.glob("*.py")):
        for m in gen.generate(
            path.read_text(), path.name, operators=OPERATORS, rng=np.random.default_rng(0)
        ):
            names.add(m.qualname)
    assert {"clamp", "mean", "is_prime", "slugify", "truncate", "count_words"} <= names
    assert {"BoundedStack.push", "BoundedStack.pop", "BoundedStack.peek"} <= names
