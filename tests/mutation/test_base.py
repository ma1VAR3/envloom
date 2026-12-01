"""Tests for the mutant contract."""

import pytest

from envloom.mutation import Mutant, apply_mutant
from envloom.mutation.base import MutationApplyError

SOURCE = "def f(x):\n    return x < 1\n"


def _mutant(original: str) -> Mutant:
    return Mutant(
        mutant_id="m-000000000000",
        file="m.py",
        qualname="f",
        operator="cmp_swap",
        line_start=2,
        line_end=2,
        original=original,
        replacement="    return x <= 1\n",
    )


def test_apply_replaces_lines() -> None:
    assert apply_mutant(SOURCE, _mutant("    return x < 1\n")) == "def f(x):\n    return x <= 1\n"


def test_apply_refuses_mismatch() -> None:
    with pytest.raises(MutationApplyError):
        apply_mutant(SOURCE, _mutant("    return x > 1\n"))
