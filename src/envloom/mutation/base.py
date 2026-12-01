"""The mutant data type and generator protocol (``docs/05`` §1).

A mutant replaces the source lines ``line_start..line_end`` of one file. Storing the original lines
lets :func:`apply_mutant` refuse to patch a file that changed (e.g. renamed differently).
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from envloom.errors import EnvloomError
from envloom.schemas._base import Record

__all__ = ["Mutant", "MutantGenerator", "MutationApplyError", "apply_mutant"]


class MutationApplyError(EnvloomError):
    """A mutant does not apply to the given source."""


class Mutant(Record):
    """One syntactic change to one function. ``mutant_id`` is a content hash (``docs/09`` §3)."""

    mutant_id: str = Field(pattern=r"^m-[0-9a-f]{12}$")
    file: str
    qualname: str
    operator: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    original: str
    """Exact original text of lines ``line_start..line_end`` (including the final newline)."""
    replacement: str
    """Replacement text for those lines."""
    description: str = ""


def apply_mutant(source: str, mutant: Mutant) -> str:
    """Return ``source`` with ``mutant`` applied.

    Raises:
        MutationApplyError: If the original lines do not match.
    """
    lines = source.splitlines(keepends=True)
    start, end = mutant.line_start - 1, mutant.line_end
    if end > len(lines) or "".join(lines[start:end]) != mutant.original:
        raise MutationApplyError(
            f"mutant {mutant.mutant_id} does not apply to {mutant.file}:{mutant.line_start}"
        )
    return "".join([*lines[:start], mutant.replacement, *lines[end:]])


@runtime_checkable
class MutantGenerator(Protocol):
    """Enumerates candidate mutants of a file deterministically."""

    def generate(
        self,
        source: str,
        file: str,
        *,
        operators: Sequence[str],
        rng: np.random.Generator,
        qualnames: Sequence[str] | None = None,
    ) -> list[Mutant]:
        """All candidate mutants of ``source`` (optionally limited to functions in ``qualnames``).

        Output is sorted by ``(line_start, operator, mutant_id)``. ``rng`` is only used to break
        ties or subsample, never for order-dependent iteration.
        """
        ...
