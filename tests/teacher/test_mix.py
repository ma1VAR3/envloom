"""Goal-driven family mix (docs/17 §4)."""

import pytest

from envloom.config.models import TeacherConfig
from envloom.errors import ConfigError
from envloom.teacher import repo_family_weights, resolve_family_mix

ALL = ["bugfix", "reconstruct", "testwrite"]


def test_goal_tables() -> None:
    mix = resolve_family_mix("bug_fixing", TeacherConfig(), ALL)
    assert mix == pytest.approx({"bugfix": 0.7, "reconstruct": 0.15, "testwrite": 0.15})
    mix = resolve_family_mix("codebase_specialization", TeacherConfig(), ALL)
    assert mix == pytest.approx({"bugfix": 0.3, "reconstruct": 0.4, "testwrite": 0.3})
    assert list(mix) == sorted(mix)


def test_general_is_equal_over_eligible() -> None:
    mix = resolve_family_mix("general", TeacherConfig(), ["testwrite", "bugfix"])
    assert mix == {"bugfix": 0.5, "testwrite": 0.5}


def test_eligibility_renormalizes() -> None:
    mix = resolve_family_mix("test_writing", TeacherConfig(), ["testwrite", "reconstruct"])
    assert mix == pytest.approx({"reconstruct": 0.15 / 0.85, "testwrite": 0.7 / 0.85})


def test_unlisted_families_fall_back_to_equal() -> None:
    mix = resolve_family_mix("bug_fixing", TeacherConfig(), ["synthetic", "other"])
    assert mix == {"other": 0.5, "synthetic": 0.5}
    # Listed families win over unlisted ones.
    assert resolve_family_mix("bug_fixing", TeacherConfig(), ["bugfix", "synthetic"]) == {
        "bugfix": 1.0
    }


def test_explicit_mix_overrides_goal() -> None:
    cfg = TeacherConfig(families_mix={"bugfix": 0.1, "testwrite": 0.3, "absent": 0.5})
    assert resolve_family_mix("bug_fixing", cfg, ALL) == pytest.approx(
        {"bugfix": 0.25, "testwrite": 0.75}
    )
    with pytest.raises(ConfigError):
        resolve_family_mix("general", TeacherConfig(families_mix={"absent": 1.0}), ALL)
    with pytest.raises(ConfigError):
        resolve_family_mix("general", TeacherConfig(), [])


def test_repo_family_weights() -> None:
    mix = {"bugfix": 0.6, "testwrite": 0.2, "reconstruct": 0.2}
    assert repo_family_weights(mix, ["testwrite", "reconstruct"]) == {
        "reconstruct": 0.5,
        "testwrite": 0.5,
    }
    assert repo_family_weights(mix, ["other"]) == {}
