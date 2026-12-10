"""Workspace summary over repositories and asset pools (``docs/11`` §5)."""

from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import AwareDatetime, Field

from envloom.catalog.base import Catalog
from envloom.reports._markdown import Cell, count_table, fmt_float, table
from envloom.reports.base import Report
from envloom.schemas._base import Record
from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.unit import Unit

__all__ = [
    "PoolCounts",
    "RepoSummaryRow",
    "WorkspaceSummaryReport",
    "workspace_summary",
    "workspace_summary_from_catalog",
]


class PoolCounts(Record):
    """Unit counts of one (repo, family) pool."""

    validated: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)


class RepoSummaryRow(Record):
    """One repository in the workspace summary."""

    repo_id: str
    name: str | None
    """``None`` when units reference a repo whose profile was not provided."""
    status: RepoStatus | None
    holdout: bool
    recommendation: str | None
    feasibility_score: float | None
    pools: dict[str, PoolCounts]


class WorkspaceSummaryReport(Report):
    """Counts of repositories by status and unit pools by family."""

    report_type: Literal["workspace"] = "workspace"
    repos_total: int = Field(ge=0)
    repos_by_status: dict[str, int]
    holdout_repos: int = Field(ge=0)
    families: list[str]
    validated_by_family: dict[str, int]
    units_by_family: dict[str, int]
    repos: list[RepoSummaryRow]

    def to_markdown(self) -> str:
        """Render the summary as Markdown."""
        out = [f"# Workspace summary ({self.repos_total} repositories)\n\n"]
        out.append(f"Held-out repositories: {self.holdout_repos}.\n\n")
        out.append("## Repositories by status\n\n")
        out.append(count_table("Status", self.repos_by_status))
        out.append("\n## Units by family\n\n")
        fam_rows: list[list[Cell]] = [
            [f, self.validated_by_family.get(f, 0), self.units_by_family.get(f, 0)]
            for f in self.families
        ]
        out.append(table(["Family", "Validated", "All statuses"], fam_rows))
        out.append("\n## Repositories\n\n")
        headers = ["Repository", "Status", "Recommendation", "Score", *self.families]
        rows: list[list[Cell]] = []
        for r in self.repos:
            label = f"{r.name} (`{r.repo_id}`)" if r.name else f"`{r.repo_id}`"
            status = (r.status or "unknown") + (" (holdout)" if r.holdout else "")
            pools: list[Cell] = []
            for f in self.families:
                p = r.pools.get(f)
                pools.append(f"{p.validated}/{p.total}" if p else None)
            rows.append([label, status, r.recommendation, fmt_float(r.feasibility_score), *pools])
        out.append(table(headers, rows))
        out.append("\nPool cells show validated/all units.\n")
        out.append(self._footer())
        return "".join(out)


def workspace_summary(
    profiles: Sequence[RepoProfile],
    units: Sequence[Unit],
    *,
    generated_at: AwareDatetime | None = None,
) -> WorkspaceSummaryReport:
    """Summarize repositories and their unit pools (all output sorted by ID and family)."""
    by_repo = {p.repo_id: p for p in profiles}
    pools: dict[str, dict[str, list[int]]] = {}
    for u in units:
        counts = pools.setdefault(u.repo_id, {}).setdefault(u.family, [0, 0])
        counts[1] += 1
        if u.status == "validated":
            counts[0] += 1
    families = sorted({u.family for u in units})
    rows = []
    for repo_id in sorted(set(by_repo) | set(pools)):
        p = by_repo.get(repo_id)
        rows.append(
            RepoSummaryRow(
                repo_id=repo_id,
                name=p.name if p else None,
                status=p.status if p else None,
                holdout=p.holdout if p else False,
                recommendation=p.feasibility.recommendation if p else None,
                feasibility_score=p.feasibility.score if p else None,
                pools={
                    f: PoolCounts(validated=c[0], total=c[1])
                    for f, c in sorted(pools.get(repo_id, {}).items())
                },
            )
        )
    return WorkspaceSummaryReport(
        generated_at=generated_at,
        repos_total=len(by_repo),
        repos_by_status=dict(sorted(Counter(p.status for p in profiles).items())),
        holdout_repos=sum(p.holdout for p in profiles),
        families=families,
        validated_by_family=dict(
            sorted(Counter(u.family for u in units if u.status == "validated").items())
        ),
        units_by_family=dict(sorted(Counter(u.family for u in units).items())),
        repos=rows,
    )


def workspace_summary_from_catalog(
    catalog: Catalog, *, generated_at: AwareDatetime | None = None
) -> WorkspaceSummaryReport:
    """Build the workspace summary from every repository and unit in a catalog."""
    return workspace_summary(catalog.list_repos(), catalog.list_units(), generated_at=generated_at)
