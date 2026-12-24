"""Goal-driven family mix (``docs/17`` §4, D-32).

The session resolves the target family shares once (and again after ``update_settings``) and
exposes them through :meth:`envloom.teacher.TeacherContext.family_mix`; the teacher renormalizes
them per repository over the families eligible there (:func:`repo_family_weights`).
"""

from collections.abc import Iterable, Mapping

from envloom.config.models import Goal, TeacherConfig
from envloom.errors import ConfigError

__all__ = ["GOAL_FAMILY_WEIGHTS", "repo_family_weights", "resolve_family_mix"]

#: Default family weights per goal before repo eligibility (``docs/17`` §4) [DECIDED]. ``general``
#: is not listed: it weights all enabled families equally.
GOAL_FAMILY_WEIGHTS: Mapping[str, Mapping[str, float]] = {
    "bug_fixing": {"bugfix": 0.7, "testwrite": 0.15, "reconstruct": 0.15},
    "test_writing": {"testwrite": 0.7, "bugfix": 0.15, "reconstruct": 0.15},
    "codebase_specialization": {"reconstruct": 0.4, "testwrite": 0.3, "bugfix": 0.3},
}


def _normalized(weights: Mapping[str, float]) -> dict[str, float]:
    positive = {k: float(v) for k, v in weights.items() if v > 0}
    total = sum(positive.values())
    return {k: positive[k] / total for k in sorted(positive)} if total > 0 else {}


def resolve_family_mix(
    goal: Goal, config: TeacherConfig, eligible: Iterable[str]
) -> dict[str, float]:
    """Target family shares for a session (``docs/17`` §4).

    Args:
        goal: The user's goal (``EnvloomConfig.goal``).
        config: Teacher settings; an explicit ``families_mix`` overrides the goal.
        eligible: Families that are enabled and eligible for at least one training repo.

    Returns:
        Shares over the eligible families with positive weight, summing to 1, in sorted order.
        Families the goal's table does not list (e.g. third-party plugins) get weight 0 unless no
        listed family is eligible, in which case all eligible families get equal weights
        [DEFAULT].

    Raises:
        ConfigError: If no family is eligible, or ``families_mix`` names none of them.
    """
    names = sorted(set(eligible))
    if not names:
        raise ConfigError("no task family is enabled and eligible for the session's repos")
    if config.families_mix is not None:
        mix = _normalized({k: v for k, v in config.families_mix.items() if k in names})
        if not mix:
            raise ConfigError(
                f"teacher.families_mix names none of the eligible families {names}; "
                "check repo eligibility (`envloom families`) or the mix"
            )
        return mix
    if goal == "general":
        return {k: 1.0 / len(names) for k in names}
    table = GOAL_FAMILY_WEIGHTS[goal]
    mix = _normalized({k: table.get(k, 0.0) for k in names})
    return mix or {k: 1.0 / len(names) for k in names}


def repo_family_weights(mix: Mapping[str, float], families: Iterable[str]) -> dict[str, float]:
    """The session mix renormalized over one repository's eligible families (``docs/17`` §4).

    Returns an empty mapping when none of the repo's families has a positive share.
    """
    return _normalized({f: mix.get(f, 0.0) for f in families})
