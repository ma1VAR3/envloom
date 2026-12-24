"""Offline operations that spend model calls: the rollout runner, calibration and estimates.

These are the library functions behind ``Workspace.rollout_runner``, ``Workspace.calibrate`` and
``Workspace.estimate_cost`` (``docs/08`` §1, §5; ``docs/17`` §6 E-13, E-14). Each takes the
workspace explicitly, so nothing here holds state.
"""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import JsonValue

from envloom.calibration import (
    CalibrationDesign,
    CalibrationPlan,
    CalibrationResult,
    default_design,
    list_calibrations,
    make_calibration_id,
    run_calibration,
)
from envloom.errors import BudgetExceededError, ConfigError
from envloom.jobs.base import JobHandle, JobReporter
from envloom.llm.rollout import PolicyModel, build_policy_model
from envloom.reports.cost import (
    CostAssumptions,
    CostEstimate,
    CostHistory,
    PlanKind,
    enforce_budget,
    estimate_plan,
)
from envloom.reports.pricing import PriceTable
from envloom.runner.agent import AgentRunner
from envloom.runner.base import BuiltinAgent, Runner, RunRequest
from envloom.runner.budget import RolloutBudget
from envloom.runner.harbor import HarborRunner
from envloom.schemas.profile import TargetProfile
from envloom.schemas.rollout import RolloutResult

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "ADHOC_OWNER",
    "build_runner",
    "calibration_policy_version",
    "cost_history",
    "estimate_workspace_cost",
    "run_task",
    "start_calibration",
]

#: Trajectory owner of rollouts run outside a session or calibration (``envloom tasks run``).
ADHOC_OWNER = "adhoc"

_log = logging.getLogger(__name__)


def calibration_policy_version(profile_id: str) -> str:
    """Policy version under which a profile's calibration rollouts are recorded [DEFAULT]."""
    return f"profile:{profile_id}"


def build_runner(ws: "Workspace", *, budget: RolloutBudget | None = None) -> Runner:
    """The configured rollout runner (``runner.harness``), wired to this workspace.

    ``builtin`` (default) runs envloom's agent on the workspace sandbox backend, stores
    trajectories in workspace storage and publishes ``llm_cost`` events; keys come from
    ``WorkspaceCredentials.inference_api_keys`` or the environment variable named in config.
    ``harbor`` drives Harbor's agents through the ``harbor`` CLI (local Docker by default).
    """
    cfg = ws.config.runner
    if cfg.harness == "harbor":
        env = ws.config.backends.sandbox.options.get("env", "docker")
        return HarborRunner(
            ws.local_cache.scratch_dir(prefix="harbor-jobs-"),
            harbor_version=ws.config.harbor.version,
            env=str(env),
            n_concurrent=cfg.max_concurrency,
        )
    keys = dict(ws.credentials.inference_api_keys) if ws.credentials else {}

    def policy(profile: TargetProfile) -> PolicyModel:
        return build_policy_model(ws.config.llm, profile, api_keys=keys)

    return AgentRunner(
        ws.context,
        policy_factory=policy,
        config=cfg,
        storage=ws.storage,
        events=ws.events,
        budget=budget,
        max_concurrency=min(cfg.max_concurrency, ws.config.resources.max_parallel_containers),
    )


def cost_history(ws: "Workspace", profile: TargetProfile | None) -> CostHistory:
    """Measurements for estimates: the profile's earlier rollouts and calibration build times."""
    costs: list[float] = []
    walls: list[float] = []
    if profile is not None:
        version = calibration_policy_version(profile.profile_id)
        for r in ws.catalog.list_rollouts(policy_version=version):
            if r.infra_error:
                continue
            if r.usage.cost_usd is not None:
                costs.append(r.usage.cost_usd)
            if r.usage.wall_s is not None:
                walls.append(r.usage.wall_s)
    materialize: dict[str, list[float]] = {}
    for run in list_calibrations(ws.storage):
        for task in run.tasks:
            if task.materialize_s > 0:
                materialize.setdefault(task.family, []).append(task.materialize_s)
    return CostHistory(rollout_cost_usd=costs, rollout_wall_s=walls, materialize_s=materialize)


def _families(ws: "Workspace", families: Sequence[str] | None) -> list[str]:
    if families is not None:
        return sorted(set(families))
    return sorted(
        name
        for name, cfg in ws.config.families.items()
        if cfg.get("enabled", True) and name not in ("detect", "imported", "synthetic")
    )


def estimate_workspace_cost(
    ws: "Workspace",
    plan: PlanKind = "calibrate",
    *,
    profile: TargetProfile | None = None,
    n_tasks: int | None = None,
    rollouts_per_task: int | None = None,
    n_units: int = 0,
    families: Sequence[str] | None = None,
    budget_usd: float | None = None,
    prices: PriceTable | None = None,
    assumptions: CostAssumptions | None = None,
) -> CostEstimate:
    """Cost and time estimate of a planned operation in this workspace (E-14).

    Defaults come from config: ``calibration.n_tasks`` / ``rollouts_per_task`` for ``calibrate``
    and ``generate``, ``teacher.group_size`` rollouts per task for ``session``. Measurements
    (:func:`cost_history`) replace the packaged assumptions once there are enough of them.
    Parallelism is ``runner.max_concurrency`` (bounded by ``resources.max_parallel_containers``)
    for rollouts and ``resources.max_parallel_cpu_jobs`` for materialization.
    """
    cfg = ws.config
    if n_tasks is None:
        n_tasks = cfg.calibration.n_tasks if plan in ("calibrate", "generate") else 0
    if rollouts_per_task is None:
        rollouts_per_task = (
            cfg.teacher.group_size if plan == "session" else cfg.calibration.rollouts_per_task
        )
    if budget_usd is None and plan == "calibrate":
        budget_usd = cfg.calibration.budget_usd
    return estimate_plan(
        plan,
        profile=profile,
        n_tasks=n_tasks,
        rollouts_per_task=rollouts_per_task,
        n_units=n_units,
        families=_families(ws, families),
        config=cfg,
        budget_usd=budget_usd,
        history=cost_history(ws, profile),
        rollout_parallelism=min(cfg.runner.max_concurrency, cfg.resources.max_parallel_containers),
        materialize_parallelism=cfg.resources.max_parallel_cpu_jobs,
        prices=prices,
        assumptions=assumptions,
    )


def start_calibration(
    ws: "Workspace",
    profile: TargetProfile,
    *,
    preset: str | None = None,
    n_tasks: int | None = None,
    rollouts_per_task: int | None = None,
    budget_usd: float | None = None,
    sizes: Sequence[int] | None = None,
    families: Sequence[str] | None = None,
    repo_ids: Sequence[str] | None = None,
    design: CalibrationDesign | None = None,
    runner: Runner | None = None,
    run_id: str | None = None,
    force: bool = False,
) -> JobHandle:
    """Check the budget, then submit a calibration job (see :meth:`Workspace.calibrate`).

    Raises:
        ConfigError: If no budget is given (argument or ``calibration.budget_usd``).
        BudgetExceededError: If the plan's upper estimate exceeds the budget, or its prices are
            unknown, and ``force`` is false.
    """
    cal = ws.config.calibration
    budget = budget_usd if budget_usd is not None else cal.budget_usd
    if budget is None:
        raise ConfigError("calibration needs a budget: pass budget_usd (or calibration.budget_usd)")
    plan = CalibrationPlan(
        run_id=run_id or make_calibration_id(),
        profile_id=profile.profile_id,
        policy_version=calibration_policy_version(profile.profile_id),
        preset=preset,
        n_tasks=n_tasks or cal.n_tasks,
        rollouts_per_task=rollouts_per_task or cal.rollouts_per_task,
        sizes=list(sizes or cal.sizes),
        families=list(families) if families is not None else cal.families,
        repo_ids=list(repo_ids) if repo_ids is not None else None,
        budget_usd=budget,
        seed=ws.config.seed,
    )
    estimate = estimate_workspace_cost(
        ws,
        "calibrate",
        profile=profile,
        n_tasks=plan.n_tasks,
        rollouts_per_task=plan.rollouts_per_task,
        families=plan.families,
        budget_usd=budget,
    )
    if not estimate.complete and not force:
        raise BudgetExceededError(
            f"unknown prices for {profile.model!r}: set pricing in the profile or pass force=True "
            "(the budget is then enforced on reported costs only)"
        )
    enforce_budget(estimate, force=force)
    used = runner or build_runner(ws, budget=RolloutBudget(budget))
    chosen = design or default_design(plan.preset)
    wave = min(ws.config.runner.max_concurrency, ws.config.resources.max_parallel_containers)

    def job(reporter: JobReporter) -> JsonValue:
        result: CalibrationResult = run_calibration(
            ws, plan, profile, design=chosen, runner=used, wave_size=wave, reporter=reporter
        )
        dumped: JsonValue = result.model_dump(mode="json")
        return dumped

    _log.info(
        "calibration %s of %s: %d tasks x %d rollouts, budget $%.2f (estimate $%.2f-$%.2f)",
        plan.run_id,
        profile.profile_id,
        plan.n_tasks,
        plan.rollouts_per_task,
        budget,
        estimate.total_low_usd,
        estimate.total_high_usd,
    )
    return ws.run_job("calibrate", job)


def run_task(
    ws: "Workspace",
    task_id: str,
    agent: TargetProfile | BuiltinAgent,
    *,
    n: int = 1,
    policy_version: str | None = None,
    owner_id: str = ADHOC_OWNER,
    budget_usd: float | None = None,
    force: bool = False,
) -> list[RolloutResult]:
    """Run ``n`` rollouts of ``agent`` on one materialized task (debugging and spot checks).

    Rollouts of a profile are recorded in the catalog under the profile's calibration version
    (so they inform later estimates); built-in agents (``oracle``/``nop``) are not recorded.

    Raises:
        BudgetExceededError: If the upper estimate exceeds ``budget_usd`` and ``force`` is false.
    """
    task = ws.catalog.get_task(task_id)
    if policy_version is None:
        policy_version = (
            calibration_policy_version(agent.profile_id)
            if isinstance(agent, TargetProfile)
            else f"builtin:{agent}"
        )
    request = RunRequest(
        task_dir=ws.storage.materialize(task.path),
        agent=agent,
        n=n,
        policy_version=policy_version,
        owner_id=owner_id,
    )
    runner = ws.rollout_runner(budget_usd=budget_usd)
    estimate = runner.estimate_cost_usd(request)
    if budget_usd is not None and not force:
        if estimate is None:
            raise BudgetExceededError("unknown prices for this profile; pass force=True")
        RolloutBudget(budget_usd).check_batch(estimate[1], f"{n} rollout(s)")
    results = runner.run(request)
    if isinstance(agent, TargetProfile):
        ws.catalog.add_rollouts(results)
    return results
