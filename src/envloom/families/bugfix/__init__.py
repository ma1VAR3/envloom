"""The ``bugfix`` family (``docs/05``): planted, documented regressions to find and fix.

Registered through the ``envloom.families`` entry point
(``bugfix = envloom.families.bugfix:Bugfix``).
"""

from envloom.families.bugfix.config import BugfixConfig, BugfixKnobs
from envloom.families.bugfix.family import Bugfix

__all__ = ["Bugfix", "BugfixConfig", "BugfixKnobs"]
