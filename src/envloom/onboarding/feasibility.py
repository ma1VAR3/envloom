"""Step 10 of onboarding: feasibility scoring (``docs/03`` §3).

Checks are *hard* (a failure means ``reject``) or *soft* (a failure means ``review``). The score
is the weighted fraction of passed checks. The tool never accepts automatically unless
``onboarding.auto_accept`` is set; the user makes the final call.

[DEFAULT] classification: installs offline, clean pass rate, flaky fraction, suite runtime and
rename equivalence and the repo base image (built, with the library importable only from ``/app``)
are hard; license (public repos), test count, line coverage, documentation
coverage, hidden-subset runtime and size are soft. For private repositories the license check is
report-only (always passes, with a note; ``docs/17`` §3).
"""

from dataclasses import dataclass
from typing import Literal

from envloom.config.models import OnboardingThresholds
from envloom.schemas.repo import Feasibility, FeasibilityCheck, LicenseInfo

__all__ = ["FeasibilityInputs", "score_feasibility"]

_WEIGHTS: dict[str, float] = {
    "installs_offline": 3.0,
    "clean_pass_rate": 3.0,
    "flaky_fraction": 2.0,
    "suite_runtime": 2.0,
    "rename_equivalent": 2.0,
    "repo_image": 2.0,
    "license_permissive": 2.0,
    "test_count": 1.5,
    "line_coverage": 1.5,
    "api_doc_coverage": 1.0,
    "hidden_runtime": 1.0,
    "size": 1.0,
}

#: Fraction of tests a rename may break before the hard check fails [DEFAULT].
MAX_RENAME_BROKEN_FRACTION = 0.01


@dataclass(frozen=True, slots=True)
class FeasibilityInputs:
    """Measurements feasibility is computed from."""

    license: LicenseInfo
    visibility: Literal["public", "private"]
    installs_offline: bool
    clean_pass_rate: float
    flaky_fraction: float
    suite_runtime_s: float
    hidden_runtime_s: float
    test_count: int
    line_coverage: float
    api_doc_coverage: float
    loc: int
    renamed: bool
    rename_broken: int
    repo_image_ok: bool = True
    """Repo base image built, and the library imports only from ``/app`` (no site-packages copy)."""
    repo_image_note: str = ""


def score_feasibility(inp: FeasibilityInputs, th: OnboardingThresholds) -> Feasibility:
    """Run every check and derive the score and recommendation."""
    checks: list[FeasibilityCheck] = []

    def add(
        name: str,
        passed: bool,
        value: float | int | str | bool | None,
        threshold: float | int | str | bool | None,
        *,
        hard: bool,
        note: str = "",
    ) -> None:
        checks.append(
            FeasibilityCheck(
                name=name, passed=passed, value=value, threshold=threshold, hard=hard, note=note
            )
        )

    if inp.visibility == "private":
        add(
            "license_permissive",
            True,
            inp.license.spdx,
            "permissive",
            hard=False,
            note="report-only for private repositories"
            + ("" if inp.license.permissive else f"; {inp.license.spdx} is not permissive"),
        )
    else:
        add(
            "license_permissive",
            inp.license.permissive,
            inp.license.spdx,
            "permissive",
            hard=False,
            note=inp.license.notes,
        )
    add("installs_offline", inp.installs_offline, inp.installs_offline, True, hard=True)
    add(
        "clean_pass_rate",
        inp.clean_pass_rate >= th.clean_pass_rate,
        round(inp.clean_pass_rate, 4),
        th.clean_pass_rate,
        hard=True,
    )
    add(
        "flaky_fraction",
        inp.flaky_fraction <= th.max_flaky_fraction,
        round(inp.flaky_fraction, 4),
        th.max_flaky_fraction,
        hard=True,
    )
    add(
        "suite_runtime",
        inp.installs_offline and inp.suite_runtime_s <= th.max_suite_runtime_s,
        round(inp.suite_runtime_s, 2),
        th.max_suite_runtime_s,
        hard=True,
    )
    add(
        "hidden_runtime",
        inp.hidden_runtime_s <= th.max_hidden_runtime_s,
        round(inp.hidden_runtime_s, 2),
        th.max_hidden_runtime_s,
        hard=False,
    )
    add("test_count", inp.test_count >= th.min_tests, inp.test_count, th.min_tests, hard=False)
    add(
        "line_coverage",
        inp.line_coverage >= th.min_line_coverage,
        round(inp.line_coverage, 4),
        th.min_line_coverage,
        hard=False,
    )
    add(
        "api_doc_coverage",
        inp.api_doc_coverage >= th.min_api_doc_coverage,
        round(inp.api_doc_coverage, 4),
        th.min_api_doc_coverage,
        hard=False,
        note="low values limit hidden-only bugfix units (eligibility), not other families",
    )
    low, high = th.loc_range
    add("size", low <= inp.loc <= high, inp.loc, f"{low}-{high}", hard=False)
    add(
        "repo_image",
        inp.installs_offline and inp.repo_image_ok,
        inp.repo_image_ok,
        True,
        hard=True,
        note=inp.repo_image_note[:300],
    )
    if inp.renamed:
        limit = max(1, int(MAX_RENAME_BROKEN_FRACTION * max(inp.test_count, 1)))
        add(
            "rename_equivalent",
            inp.rename_broken <= limit,
            inp.rename_broken,
            limit,
            hard=True,
            note="tests passing upstream but failing after renaming (excluded)",
        )
    total = sum(_WEIGHTS.get(c.name, 1.0) for c in checks)
    score = sum(_WEIGHTS.get(c.name, 1.0) for c in checks if c.passed) / total
    recommendation: Literal["accept", "review", "reject"]
    if any(c.hard and not c.passed for c in checks):
        recommendation = "reject"
    elif any(not c.passed for c in checks):
        recommendation = "review"
    else:
        recommendation = "accept"
    return Feasibility(score=round(score, 4), checks=checks, recommendation=recommendation)
