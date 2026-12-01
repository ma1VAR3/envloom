"""Tests for onboarding artifact schemas."""

from envloom.schemas import CoverageMap


def test_tests_for_lines() -> None:
    cov = CoverageMap(
        repo_id="r-x-00000000",
        tests=["t::a", "t::b", "t::c"],
        files={"m.py": {"3": [0, 2], "4": [1], "9": [1]}},
    )
    assert cov.tests_for_lines("m.py", range(3, 5)) == ["t::a", "t::b", "t::c"]
    assert cov.tests_for_lines("m.py", range(5, 9)) == []
    assert cov.tests_for_lines("other.py", range(1, 100)) == []
