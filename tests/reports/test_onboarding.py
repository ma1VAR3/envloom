import json

from envloom.reports import OnboardingReport, onboarding_report, onboarding_summary
from tests.fakes import minilib_profile
from tests.reports.data import GOLDEN_TIME, other_profile, profile_with_checks
from tests.reports.golden import assert_golden


def test_onboarding_report_fields() -> None:
    r = onboarding_report(profile_with_checks(), capacity={"testwrite": 5, "bugfix": 20})
    assert r.recommendation == "review"
    assert [c.name for c in r.failed_checks] == ["min_tests", "loc_range"]
    assert r.flaky == sorted(r.flaky)
    assert list(r.capacity) == ["bugfix", "testwrite"]
    assert list(r.timings) == ["fetch", "inventory"]
    assert r.generated_at is None


def test_onboarding_report_markdown_golden() -> None:
    r = onboarding_report(profile_with_checks(), capacity={"bugfix": 20})
    assert_golden("onboarding.md", r.to_markdown())


def test_onboarding_report_json_round_trips_and_is_deterministic() -> None:
    a = onboarding_report(profile_with_checks()).to_json()
    b = onboarding_report(profile_with_checks()).to_json()
    assert a == b
    data = json.loads(a)
    assert data["report_type"] == "onboarding"
    assert data["schema_version"] == 1
    assert OnboardingReport.model_validate(data).to_json() == a


def test_minimal_profile_renders_without_optional_sections() -> None:
    md = onboarding_report(minilib_profile()).to_markdown()
    assert "Estimated capacity" not in md
    assert "Timings" not in md
    assert "Flaky tests (excluded" not in md
    assert "_none_" in md  # empty checks table


def test_generated_at_only_when_passed() -> None:
    md = onboarding_report(minilib_profile(), generated_at=GOLDEN_TIME).to_markdown()
    assert "2026-11-30T00:00:00+00:00" in md


def test_summary_sorted_and_counted() -> None:
    s = onboarding_summary([other_profile(), profile_with_checks()])
    assert [r.name for r in s.repos] == ["minilib", "otherlib"]
    assert s.by_recommendation == {"reject": 1, "review": 1}
    assert s.repos[0].failed_checks == ["loc_range", "min_tests"]
    assert_golden("onboarding_summary.md", s.to_markdown())
