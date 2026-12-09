"""Source mutations shared by the ``bugfix`` and ``testwrite`` families.

See ``docs/05`` §1 and ``docs/18`` §1. This is a library package, not a family: families import
it, the core does not. Everything here is a pure text transformation; nothing imports or runs
repository code.

Public API:

- :class:`Mutant`, :class:`MutantGenerator`, :func:`apply_mutant`, :class:`MutationApplyError`:
  the contract (``envloom.mutation.base``).
- :class:`LibcstMutantGenerator` and :data:`OPERATORS`: the default generator with the twelve
  operators of ``docs/05`` §1.1; :data:`MISSING_BEHAVIOR_OPERATORS` marks the ones that remove
  behavior.
- :func:`apply_mutants`, :func:`apply_mutants_to_dir`: apply several mutants to a source or to a
  writable repository copy.
- :func:`semantic_rewrite`, :data:`REWRITES`, :class:`RewriteResult`: deterministic
  semantics-preserving rewrites (decoys, naturalization baselines, ``testwrite`` brittleness).
- :func:`function_span`, :func:`replace_function`, :func:`unified_diff`: text helpers.
"""

from envloom.mutation.apply import (
    apply_mutants,
    apply_mutants_to_dir,
    function_span,
    replace_function,
    unified_diff,
)
from envloom.mutation.base import Mutant, MutantGenerator, MutationApplyError, apply_mutant
from envloom.mutation.operators import (
    MISSING_BEHAVIOR_OPERATORS,
    OPERATORS,
    LibcstMutantGenerator,
    make_mutant_id,
)
from envloom.mutation.rewrite import REWRITES, AppliedRewrite, RewriteResult, semantic_rewrite

__all__ = [
    "MISSING_BEHAVIOR_OPERATORS",
    "OPERATORS",
    "REWRITES",
    "AppliedRewrite",
    "LibcstMutantGenerator",
    "Mutant",
    "MutantGenerator",
    "MutationApplyError",
    "RewriteResult",
    "apply_mutant",
    "apply_mutants",
    "apply_mutants_to_dir",
    "function_span",
    "make_mutant_id",
    "replace_function",
    "semantic_rewrite",
    "unified_diff",
]
