"""Reports and the cost dry-run (``docs/11`` §4-§5).

Every report is a pydantic model (JSON is the source of truth) with a deterministic Markdown
rendering. Library functions take schema objects or a :class:`~envloom.catalog.Catalog`; reports
are written to workspace :class:`~envloom.storage.Storage` with :func:`write_report`.
"""

from envloom.reports.assets import (
    AssetPoolReport,
    asset_pool_report,
    asset_pool_report_from_catalog,
    asset_pool_reports,
)
from envloom.reports.base import Report, write_report, write_report_files
from envloom.reports.cost import (
    BudgetCheck,
    BuildLLMRole,
    CostAssumptions,
    CostEstimate,
    CostHistory,
    CostLine,
    PlanKind,
    PricingRunnerCostEstimator,
    build_cost_estimate,
    default_cost_assumptions,
    enforce_budget,
    estimate_build_llm,
    estimate_cost,
    estimate_materialization,
    estimate_plan,
    estimate_rollouts,
    load_cost_assumptions,
    load_target_profile,
)
from envloom.reports.loading import load_records
from envloom.reports.onboarding import (
    OnboardingReport,
    OnboardingSummaryReport,
    onboarding_report,
    onboarding_summary,
)
from envloom.reports.pricing import (
    PriceEntry,
    PriceTable,
    default_price_table,
    load_price_table,
    token_cost_usd,
)
from envloom.reports.tasks import TaskGateReport, task_gate_report
from envloom.reports.workspace import (
    WorkspaceSummaryReport,
    workspace_summary,
    workspace_summary_from_catalog,
)
from envloom.reports.writers import write_asset_reports, write_onboarding_reports

__all__ = [
    "AssetPoolReport",
    "BudgetCheck",
    "BuildLLMRole",
    "CostAssumptions",
    "CostEstimate",
    "CostHistory",
    "CostLine",
    "OnboardingReport",
    "OnboardingSummaryReport",
    "PlanKind",
    "PriceEntry",
    "PriceTable",
    "PricingRunnerCostEstimator",
    "Report",
    "TaskGateReport",
    "WorkspaceSummaryReport",
    "asset_pool_report",
    "asset_pool_report_from_catalog",
    "asset_pool_reports",
    "build_cost_estimate",
    "default_cost_assumptions",
    "default_price_table",
    "enforce_budget",
    "estimate_build_llm",
    "estimate_cost",
    "estimate_materialization",
    "estimate_plan",
    "estimate_rollouts",
    "load_cost_assumptions",
    "load_price_table",
    "load_records",
    "load_target_profile",
    "onboarding_report",
    "onboarding_summary",
    "task_gate_report",
    "token_cost_usd",
    "workspace_summary",
    "workspace_summary_from_catalog",
    "write_asset_reports",
    "write_onboarding_reports",
    "write_report",
    "write_report_files",
]
