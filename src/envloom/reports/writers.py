"""Write reports for a whole workspace from its catalog into its storage (``docs/02`` §3 layout)."""

from collections.abc import Sequence

from envloom.catalog.base import Catalog
from envloom.reports.assets import asset_pool_reports
from envloom.reports.base import write_report
from envloom.reports.onboarding import onboarding_report, onboarding_summary
from envloom.reports.workspace import workspace_summary
from envloom.storage.base import Storage

__all__ = ["write_asset_reports", "write_onboarding_reports"]


def write_onboarding_reports(
    catalog: Catalog, storage: Storage, repo_ids: Sequence[str] | None = None
) -> list[str]:
    """Write ``repos/<id>/reports/onboarding.{json,md}`` per repo plus a multi-repo summary.

    The summary goes to ``reports/onboarding_summary.{json,md}`` when more than one repo is
    reported. Returns the written keys.
    """
    profiles = catalog.list_repos()
    if repo_ids is not None:
        wanted = set(repo_ids)
        profiles = [p for p in profiles if p.repo_id in wanted]
    keys: list[str] = []
    for p in profiles:
        keys += write_report(storage, f"repos/{p.repo_id}/reports/onboarding", onboarding_report(p))
    if len(profiles) > 1:
        keys += write_report(storage, "reports/onboarding_summary", onboarding_summary(profiles))
    return keys


def write_asset_reports(catalog: Catalog, storage: Storage) -> list[str]:
    """Write ``assets/<repo>/<family>/reports/assets.{json,md}`` per pool and a workspace summary.

    The summary goes to ``reports/workspace.{json,md}``. Returns the written keys.
    """
    units = catalog.list_units()
    keys: list[str] = []
    for report in asset_pool_reports(units):
        prefix = f"assets/{report.repo_id}/{report.family}/reports/assets"
        keys += write_report(storage, prefix, report)
    summary = workspace_summary(catalog.list_repos(), units)
    keys += write_report(storage, "reports/workspace", summary)
    return keys
