"""Onboarding / feasibility reports (``docs/03`` §5, ``docs/11`` §5)."""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import AwareDatetime, Field

from envloom.reports._markdown import Cell, fmt_float, fmt_pct, kv_table, table
from envloom.reports.base import Report
from envloom.schemas._base import Record
from envloom.schemas.repo import FeasibilityCheck, RepoProfile, RepoStatus

__all__ = [
    "OnboardingReport",
    "OnboardingSummaryReport",
    "OnboardingSummaryRow",
    "onboarding_report",
    "onboarding_summary",
]

Recommendation = Literal["accept", "review", "reject"]


class OnboardingReport(Report):
    """Feasibility report of one onboarded repository, derived from its :class:`RepoProfile`."""

    report_type: Literal["onboarding"] = "onboarding"
    repo_id: str
    name: str
    source_url: str
    source_ref: str
    archive_sha256: str
    visibility: Literal["public", "private"]
    status: RepoStatus
    holdout: bool
    license_spdx: str
    license_permissive: bool
    license_notes: str
    python_version: str
    pinned_requirements: int = Field(ge=0)
    fork_namespace: str
    base_image_digest: str
    network: str
    tests_total: int = Field(ge=0)
    tests_runtime_s: float = Field(ge=0.0)
    tests_clean_pass_rate: float
    flaky: list[str]
    excluded: list[str]
    split_ratio: float
    split_seed: int
    line_coverage: float
    per_test_contexts: bool
    doc_passages: int = Field(ge=0)
    doc_sources: list[str]
    api_doc_coverage: float
    functions: int = Field(ge=0)
    public_functions: int = Field(ge=0)
    loc: int = Field(ge=0)
    files: int = Field(ge=0)
    modules: int = Field(ge=0)
    feasibility_score: float
    recommendation: Recommendation
    checks: list[FeasibilityCheck]
    timings: dict[str, float]
    capacity: dict[str, int] = Field(default_factory=dict)
    """Rough count of candidate units per family, if the caller estimated it."""
    tool_version: str

    @property
    def failed_checks(self) -> list[FeasibilityCheck]:
        """Checks that did not pass, in report order."""
        return [c for c in self.checks if not c.passed]

    def to_markdown(self) -> str:
        """Render the report as Markdown."""
        out = [f"# Onboarding report: {self.name} (`{self.repo_id}`)\n\n"]
        out.append(
            f"**Recommendation: {self.recommendation.upper()}** "
            f"(feasibility score {fmt_float(self.feasibility_score)}; status `{self.status}`"
            f"{'; held out' if self.holdout else ''}). The final call is the user's "
            "(`envloom accept|reject`).\n"
        )
        out.append("\n## Source and license\n\n")
        out.append(
            kv_table(
                [
                    ("Source", self.source_url),
                    ("Ref", self.source_ref),
                    ("Archive SHA-256", self.archive_sha256),
                    ("Visibility", self.visibility),
                    ("License (SPDX)", self.license_spdx),
                    ("Permissive", self.license_permissive),
                    ("License notes", self.license_notes or None),
                    ("Fork namespace", self.fork_namespace),
                ]
            )
        )
        out.append("\n## Environment\n\n")
        out.append(
            kv_table(
                [
                    ("Python", self.python_version),
                    ("Pinned requirements", self.pinned_requirements),
                    ("Base image", self.base_image_digest),
                    ("Network", self.network),
                ]
            )
        )
        out.append("\n## Tests\n\n")
        out.append(
            kv_table(
                [
                    ("Collected tests", self.tests_total),
                    ("Suite runtime (s)", fmt_float(self.tests_runtime_s, 1)),
                    ("Clean pass rate (excl. flaky)", fmt_pct(self.tests_clean_pass_rate)),
                    ("Flaky tests", len(self.flaky)),
                    ("Excluded tests", len(self.excluded)),
                    ("Visible/hidden split ratio", fmt_float(self.split_ratio)),
                    ("Split seed", self.split_seed),
                    ("Line coverage", fmt_pct(self.line_coverage)),
                    ("Per-test coverage contexts", self.per_test_contexts),
                ]
            )
        )
        if self.flaky:
            out.append("\nFlaky tests (excluded from gating and verification):\n\n")
            out.extend(f"- `{t}`\n" for t in self.flaky)
        out.append("\n## Docs and code\n\n")
        out.append(
            kv_table(
                [
                    ("Doc passages", self.doc_passages),
                    ("Doc sources", ", ".join(self.doc_sources) or None),
                    ("API doc coverage", fmt_pct(self.api_doc_coverage)),
                    ("Functions (public)", f"{self.functions} ({self.public_functions})"),
                    ("Lines of code", self.loc),
                    ("Files / modules", f"{self.files} / {self.modules}"),
                ]
            )
        )
        out.append("\n## Feasibility checks\n\n")
        rows: list[list[Cell]] = [
            [
                c.name,
                "pass" if c.passed else "FAIL",
                "hard" if c.hard else "soft",
                _value(c.value),
                _value(c.threshold),
                c.note or None,
            ]
            for c in self.checks
        ]
        out.append(table(["Check", "Result", "Kind", "Value", "Threshold", "Note"], rows))
        if self.capacity:
            out.append("\n## Estimated capacity\n\n")
            out.append(
                table(
                    ["Family", "Candidate units (rough)"],
                    [[k, v] for k, v in sorted(self.capacity.items())],
                )
            )
        if self.timings:
            out.append("\n## Timings\n\n")
            out.append(
                table(
                    ["Step", "Seconds"],
                    [[k, fmt_float(v)] for k, v in sorted(self.timings.items())],
                )
            )
        out.append(self._footer())
        return "".join(out)


def _value(v: float | int | str | bool | None) -> Cell:
    if isinstance(v, float) and not v.is_integer():
        return fmt_float(v, 3)
    return v


def onboarding_report(
    profile: RepoProfile,
    *,
    capacity: Mapping[str, int] | None = None,
    generated_at: AwareDatetime | None = None,
) -> OnboardingReport:
    """Build the onboarding report of one repository from its profile.

    Args:
        profile: The repository's onboarding result.
        capacity: Optional rough candidate-unit counts per family.
        generated_at: Timestamp to embed; omitted by default so output is deterministic.
    """
    return OnboardingReport(
        generated_at=generated_at,
        repo_id=profile.repo_id,
        name=profile.name,
        source_url=profile.source.url,
        source_ref=profile.source.ref,
        archive_sha256=profile.source.archive_sha256,
        visibility=profile.visibility,
        status=profile.status,
        holdout=profile.holdout,
        license_spdx=profile.license.spdx,
        license_permissive=profile.license.permissive,
        license_notes=profile.license.notes,
        python_version=profile.python.version,
        pinned_requirements=len(profile.python.requires),
        fork_namespace=profile.fork.namespace,
        base_image_digest=profile.env.base_image_digest,
        network=profile.env.network,
        tests_total=profile.tests.total,
        tests_runtime_s=profile.tests.runtime_s,
        tests_clean_pass_rate=profile.tests.clean_pass_rate,
        flaky=sorted(profile.tests.flaky),
        excluded=sorted(profile.tests.excluded),
        split_ratio=profile.split.ratio,
        split_seed=profile.split.seed,
        line_coverage=profile.coverage.line_rate,
        per_test_contexts=profile.coverage.per_test_contexts,
        doc_passages=profile.docs.passages,
        doc_sources=sorted(profile.docs.sources),
        api_doc_coverage=profile.docs.api_doc_coverage,
        functions=profile.functions.count,
        public_functions=profile.functions.public,
        loc=profile.size.loc,
        files=profile.size.files,
        modules=profile.size.modules,
        feasibility_score=profile.feasibility.score,
        recommendation=profile.feasibility.recommendation,
        checks=list(profile.feasibility.checks),
        timings=dict(sorted(profile.timings.items())),
        capacity=dict(sorted((capacity or {}).items())),
        tool_version=profile.tool_version,
    )


class OnboardingSummaryRow(Record):
    """One repository in the multi-repo onboarding summary."""

    repo_id: str
    name: str
    status: RepoStatus
    holdout: bool
    recommendation: Recommendation
    feasibility_score: float
    tests_total: int
    line_coverage: float
    api_doc_coverage: float
    loc: int
    failed_checks: list[str]


class OnboardingSummaryReport(Report):
    """Multi-repo onboarding summary, produced when several repos are onboarded together."""

    report_type: Literal["onboarding_summary"] = "onboarding_summary"
    repos: list[OnboardingSummaryRow]
    by_recommendation: dict[str, int]

    def to_markdown(self) -> str:
        """Render the summary as Markdown."""
        out = [f"# Onboarding summary ({len(self.repos)} repositories)\n\n"]
        counts = ", ".join(f"{k}: {v}" for k, v in sorted(self.by_recommendation.items()))
        out.append(f"Recommendations: {counts or 'none'}.\n\n")
        rows: list[list[Cell]] = [
            [
                f"{r.name} (`{r.repo_id}`)",
                r.recommendation,
                fmt_float(r.feasibility_score),
                r.status + (" (holdout)" if r.holdout else ""),
                r.tests_total,
                fmt_pct(r.line_coverage),
                fmt_pct(r.api_doc_coverage),
                r.loc,
                ", ".join(r.failed_checks) or None,
            ]
            for r in self.repos
        ]
        out.append(
            table(
                [
                    "Repository",
                    "Recommendation",
                    "Score",
                    "Status",
                    "Tests",
                    "Coverage",
                    "API doc cov.",
                    "LOC",
                    "Failed checks",
                ],
                rows,
            )
        )
        out.append(self._footer())
        return "".join(out)


def onboarding_summary(
    profiles: Sequence[RepoProfile], *, generated_at: AwareDatetime | None = None
) -> OnboardingSummaryReport:
    """Summarize several onboarded repositories (sorted by ``repo_id``)."""
    rows = [
        OnboardingSummaryRow(
            repo_id=p.repo_id,
            name=p.name,
            status=p.status,
            holdout=p.holdout,
            recommendation=p.feasibility.recommendation,
            feasibility_score=p.feasibility.score,
            tests_total=p.tests.total,
            line_coverage=p.coverage.line_rate,
            api_doc_coverage=p.docs.api_doc_coverage,
            loc=p.size.loc,
            failed_checks=sorted(c.name for c in p.feasibility.checks if not c.passed),
        )
        for p in sorted(profiles, key=lambda p: p.repo_id)
    ]
    by_rec: dict[str, int] = {}
    for r in rows:
        by_rec[r.recommendation] = by_rec.get(r.recommendation, 0) + 1
    return OnboardingSummaryReport(
        generated_at=generated_at, repos=rows, by_recommendation=dict(sorted(by_rec.items()))
    )
