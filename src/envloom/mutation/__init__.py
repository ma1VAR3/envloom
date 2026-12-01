"""Source mutations shared by the ``bugfix`` and ``testwrite`` families.

See ``docs/05`` §1 and ``docs/18`` §1.

This is a library package, not a family: families import it, the core does not.
"""

from envloom.mutation.base import Mutant, MutantGenerator, apply_mutant

__all__ = ["Mutant", "MutantGenerator", "apply_mutant"]
