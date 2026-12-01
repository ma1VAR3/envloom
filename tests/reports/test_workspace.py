from envloom.reports import workspace_summary, workspace_summary_from_catalog
from tests.fakes import MINILIB_REPO_ID, MemoryCatalog
from tests.reports.data import OTHER_REPO_ID, other_profile, pool_units, profile_with_checks, unit
from tests.reports.golden import assert_golden


def test_workspace_summary() -> None:
    s = workspace_summary([other_profile(), profile_with_checks()], pool_units())
    assert s.repos_total == 2
    assert s.repos_by_status == {"accepted": 1, "rejected": 1}
    assert s.holdout_repos == 1
    assert s.families == ["bugfix", "testwrite"]
    assert s.validated_by_family == {"bugfix": 4, "testwrite": 1}
    assert s.units_by_family == {"bugfix": 7, "testwrite": 1}
    assert [r.repo_id for r in s.repos] == [MINILIB_REPO_ID, OTHER_REPO_ID]
    assert s.repos[0].pools["bugfix"].validated == 3
    assert_golden("workspace.md", s.to_markdown())


def test_units_without_profile_are_listed() -> None:
    s = workspace_summary([], [unit(1, repo_id="r-ghost-22222222")])
    assert s.repos_total == 0
    assert s.repos[0].name is None
    assert "`r-ghost-22222222`" in s.to_markdown()


def test_from_catalog() -> None:
    catalog = MemoryCatalog()
    catalog.upsert_repo(profile_with_checks())
    catalog.upsert_units(pool_units())
    s = workspace_summary_from_catalog(catalog)
    assert s.repos_total == 1
    assert len(s.repos) == 2  # OTHER_REPO_ID appears through its units
