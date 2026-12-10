"""Tests for semantics-preserving rewrites and mutant application helpers."""

from pathlib import Path

import numpy as np
import pytest

from envloom.mutation import (
    OPERATORS,
    LibcstMutantGenerator,
    Mutant,
    MutationApplyError,
    apply_mutants,
    apply_mutants_to_dir,
    function_span,
    replace_function,
    semantic_rewrite,
    unified_diff,
)

SRC = """def f(a, b, *args, **kw):
    if a in b:
        x = 1
    else:
        x = 2
    if a < x:
        y = obj.x
    else:
        y = 0
    return y + g(x=x)


class C:
    @staticmethod
    def m(v):
        res = v
        return res


def unsafe(v):
    total = v
    return [total for _ in range(2)] + list(locals())
"""


def _exec(source: str, name: str, *args: object) -> object:
    ns: dict[str, object] = {"obj": type("O", (), {"x": 7}), "g": lambda x: x}
    exec(compile(source, "<t>", "exec"), ns)  # test-only: trusted literal source
    fn = ns[name]
    assert callable(fn)
    return fn(*args)


def test_rewrite_changes_text_not_behavior() -> None:
    result = semantic_rewrite(SRC)
    assert result.source != SRC
    rewrites = {(a.qualname, a.rewrite) for a in result.applied}
    assert ("f", "invert_if") in rewrites
    assert ("f", "mirror_compare") in rewrites
    assert ("f", "rename_locals") in rewrites
    assert "unsafe" not in result.changed_qualnames
    assert "g(x=x_value)" in result.source and "obj.x" in result.source
    for a, b in [(1, [1]), (5, [1]), (0, []), (3, [3])]:
        assert _exec(SRC, "f", a, b) == _exec(result.source, "f", a, b)


def test_rewrite_deterministic_and_filterable() -> None:
    assert semantic_rewrite(SRC) == semantic_rewrite(SRC)
    only = semantic_rewrite(SRC, qualnames=["C.m"])
    assert only.changed_qualnames == ["C.m"]
    none = semantic_rewrite(SRC, qualnames=["missing"])
    assert none.source == SRC and not none.applied
    with pytest.raises(ValueError, match="unknown"):
        semantic_rewrite(SRC, rewrites=["bogus"])


def test_function_span_and_replace() -> None:
    assert function_span(SRC, "C.m") == (14, 17)
    assert function_span(SRC, "nope") is None
    assert function_span(SRC, "C") is None
    assert function_span("def (", "f") is None
    new = replace_function(SRC, "unsafe", "def unsafe(v):\n    return v")
    assert "def unsafe(v):\n    return v\n" in new
    with pytest.raises(MutationApplyError):
        replace_function(SRC, "nope", "x")


def test_apply_multiple_mutants_and_dir(tmp_path: Path) -> None:
    gen = LibcstMutantGenerator()
    mutants = gen.generate(SRC, "m.py", operators=OPERATORS, rng=np.random.default_rng(0))
    by_fn: dict[str, Mutant] = {}
    for m in mutants:
        by_fn.setdefault(m.qualname, m)
    picked = list(by_fn.values())
    assert len(picked) >= 2
    out = apply_mutants(SRC, picked)
    assert out != SRC
    (tmp_path / "m.py").write_text(SRC)
    assert apply_mutants_to_dir(tmp_path, picked) == ["m.py"]
    assert (tmp_path / "m.py").read_text() == out
    with pytest.raises(MutationApplyError, match="overlap"):
        apply_mutants(SRC, [mutants[0], mutants[0]])
    other = mutants[0].model_copy(update={"file": "other.py"})
    with pytest.raises(MutationApplyError, match="single file"):
        apply_mutants(SRC, [mutants[0], other])


def test_unified_diff_format() -> None:
    diff = unified_diff("a\nb\n", "a\nc", "x.py")
    assert diff.startswith("--- a/x.py\n+++ b/x.py\n")
    assert "\\ No newline at end of file" in diff
    assert unified_diff("same\n", "same\n", "x.py") == ""
