"""Offline calibration: run a profile on designed variants, estimate its ability (``docs/08`` §1).

:func:`run_calibration` is the body of ``ws.calibrate``:

1. the design chooses variant specs (:class:`~envloom.calibration.design.CalibrationDesign`);
2. tasks are materialized (gates included) and run in waves through the runner, each wave only
   after the budget check passes for the spend so far plus the wave's *upper* cost estimate;
3. every result goes to the catalog (``policy_version = plan.policy_version``) and its trajectory
   to ``trajectories/<run_id>/<rollout_id>.json``;
4. a difficulty model is fitted on a **separate offline chain** (``advance(..., new_chain=True)``)
   from the run's results, and the profile's ability ``theta`` (mean, sd) is stored with the run.

Results live at ``calibrations/<run_id>/{plan,result,model}.json`` (write-once keys per run;
``docs/17`` §2.1). :func:`latest_calibration` finds the newest run of a profile so sessions and
batch generation can start from its ability (``docs/07`` §9 cold start). A run is resumable:
calling it again with the same ``run_id`` skips rollouts already in the catalog.
"""

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal

from pydantic import Field, ValidationError

from envloom.calibration.design import CalibrationDesign, CalibrationPlan
from envloom.errors import EnvloomError
from envloom.ids import canonical_json, make_session_id
from envloom.jobs.base import JobReporter
from envloom.materialize.pipeline import spec_of_task
from envloom.runner.base import Runner, RunRequest
from envloom.runner.budget import RolloutBudget
from envloom.schemas._base import Record, VersionedRecord
from envloom.schemas.profile import TargetProfile
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed
from envloom.storage.base import Storage

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "CALIBRATION_PREFIX",
    "CalibrationResult",
    "CalibrationTaskSummary",
    "calibration_key",
    "latest_calibration",
    "list_calibrations",
    "make_calibration_id",
    "rollout_id_for",
    "run_calibration",
]

_log = logging.getLogger(__name__)

#: Storage prefix of calibration runs.
CALIBRATION_PREFIX = "calibrations/"

CalibrationStatus = Literal["completed", "budget_exhausted", "cancelled"]


def make_calibration_id() -> str:
    """A new, time-sortable calibration run ID ``c-<ULID>``."""
    return "c-" + make_session_id()[2:]


def calibration_key(run_id: str, name: str) -> str:
    """Storage key of a run's file (``plan.json``, ``result.json``, ``model.json``)."""
    return f"{CALIBRATION_PREFIX}{run_id}/{name}"


def rollout_id_for(run_id: str, task_id: str, attempt: int) -> str:
    """Deterministic rollout ID of attempt ``attempt`` on a task (makes runs resumable)."""
    return f"{run_id}.{task_id}.{attempt}"


class CalibrationTaskSummary(Record):
    """Per-task outcome of a calibration run."""

    task_id: str
    variant_id: str
    repo_id: str
    family: str
    n_units: int = Field(ge=1)
    rollouts: int = Field(ge=0)
    usable: int = Field(ge=0)
    """Rollouts without infra errors."""
    mean_reward: float | None = None
    materialize_s: float = Field(default=0.0, ge=0.0)


class CalibrationResult(VersionedRecord):
    """``calibrations/<run_id>/result.json``: what a run measured."""

    run_id: str
    profile_id: str
    provider: str
    model: str
    policy_version: str
    preset: str | None = None
    status: CalibrationStatus
    theta_mean: float | None = None
    """Posterior mean of the profile's ability on the offline chain (``None``: no usable data)."""
    theta_sd: float | None = None
    n_tasks_planned: int = Field(ge=0)
    n_rollouts: int = Field(ge=0)
    n_usable: int = Field(ge=0)
    n_infra_errors: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    budget_usd: float | None = None
    tasks: list[CalibrationTaskSummary] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)
    """Variant ID -> why it was not run (materialization failed, invalid task)."""
    trajectories_prefix: str
    model_state_key: str | None = None

    def prior(self) -> tuple[float, float] | None:
        """``(mean, sd)`` to start a chain from (``IrtModel.advance(prior_mean=, prior_sd=)``)."""
        if self.theta_mean is None or self.theta_sd is None:
            return None
        return self.theta_mean, self.theta_sd


def list_calibrations(storage: Storage, profile_id: str | None = None) -> list[CalibrationResult]:
    """Finished calibration runs (optionally of one profile), oldest first."""
    out = []
    for key in sorted(storage.list_keys(CALIBRATION_PREFIX)):
        if not key.endswith("/result.json"):
            continue
        try:
            result = CalibrationResult.model_validate_json(storage.read_bytes(key))
        except (ValidationError, ValueError) as exc:
            _log.warning("ignoring unreadable calibration result %s: %s", key, exc)
            continue
        if profile_id is None or result.profile_id == profile_id:
            out.append(result)
    return sorted(out, key=lambda r: r.run_id)


def latest_calibration(storage: Storage, profile_id: str) -> CalibrationResult | None:
    """The newest run of ``profile_id`` that estimated an ability, if any."""
    runs = [r for r in list_calibrations(storage, profile_id) if r.prior() is not None]
    return runs[-1] if runs else None


def _write_once(storage: Storage, key: str, body: Record) -> None:
    if not storage.exists(key):
        storage.write_bytes(key, canonical_json(body.model_dump(mode="json")))


def run_calibration(
    ws: "Workspace",
    plan: CalibrationPlan,
    profile: TargetProfile,
    *,
    design: CalibrationDesign,
    runner: Runner,
    wave_size: int = 4,
    reporter: JobReporter | None = None,
) -> CalibrationResult:
    """Run a calibration (see the module docstring) and store its result.

    Args:
        ws: The workspace.
        plan: The run's parameters (its ``run_id`` names the stored files).
        profile: The target profile (its ``profile_id`` must match the plan's).
        design: Chooses the variants.
        runner: Runs rollouts (the built-in agent runner by default).
        wave_size: Tasks run concurrently per wave (the budget is checked per wave).
        reporter: Job progress and cancellation.
    """
    if profile.profile_id != plan.profile_id:
        raise EnvloomError(f"plan is for {plan.profile_id!r}, profile is {profile.profile_id!r}")
    _write_once(ws.storage, calibration_key(plan.run_id, "plan.json"), plan)
    specs = design.select(ws, plan)[: plan.n_tasks]
    done = {
        r.rollout_id: r
        for r in ws.catalog.list_rollouts(policy_version=plan.policy_version)
        if r.rollout_id.startswith(plan.run_id + ".")
    }
    budget = RolloutBudget(
        plan.budget_usd, spent_usd=sum(r.usage.cost_usd or 0.0 for r in done.values())
    )
    results: list[RolloutResult] = list(done.values())
    tasks: list[tuple[VariantSpec, Task, float]] = []
    skipped: dict[str, str] = {}
    built: dict[str, str] = {}  # task ID -> first variant that produced it
    status: CalibrationStatus = "completed"
    total = len(specs)
    for start in range(0, total, max(wave_size, 1)):
        if reporter is not None and reporter.cancelled:
            status = "cancelled"
            break
        wave: list[RunRequest] = []
        wave_tasks: list[tuple[VariantSpec, Task, float]] = []
        for spec in specs[start : start + wave_size]:
            began = time.monotonic()
            try:
                task = ws.materialize(spec)
            except EnvloomError as exc:
                skipped[spec.variant_id] = f"materialization failed: {exc}"
                continue
            elapsed = time.monotonic() - began
            if task.status != "valid":
                failed = sorted(g.name for g in task.gates if not g.passed)
                skipped[spec.variant_id] = f"invalid task (failed gates: {failed})"
                continue
            if task.task_id in built:
                # Two variants can build the same task when the family drops masked units.
                skipped[spec.variant_id] = f"same task as {built[task.task_id]} ({task.task_id})"
                continue
            built[task.task_id] = spec.variant_id
            if task.variant_id != spec.variant_id:
                spec = spec_of_task(task, ws.catalog.get_units(task.units)) or spec
            wave_tasks.append((spec, task, elapsed))
            ids = [
                rid
                for k in range(plan.rollouts_per_task)
                if (rid := rollout_id_for(plan.run_id, task.task_id, k)) not in done
            ]
            if ids:
                wave.append(
                    RunRequest(
                        task_dir=ws.storage.materialize(task.path),
                        agent=profile,
                        n=len(ids),
                        policy_version=plan.policy_version,
                        owner_id=plan.run_id,
                        rollout_ids=ids,
                        group_id=f"{plan.run_id}.{task.task_id}",
                    )
                )
        estimates = [runner.estimate_cost_usd(request) for request in wave]
        high = sum(e[1] for e in estimates if e is not None)
        if wave and not budget.fits(high):
            _log.info(
                "calibration %s: stopping, $%.4f spent and the next wave may cost up to $%.4f "
                "(budget $%.2f)",
                plan.run_id,
                budget.spent_usd,
                high,
                plan.budget_usd or 0.0,
            )
            status = "budget_exhausted"
            break
        tasks.extend(wave_tasks)
        batch = _run_wave(runner, wave)
        for rollout in batch:
            budget.add(rollout.usage.cost_usd)
        ws.catalog.add_rollouts(batch)
        results.extend(batch)
        if reporter is not None:
            reporter.progress(
                min(start + wave_size, total), total, f"calibrated {len(results)} rollouts"
            )
    result = _summarize(ws, plan, profile, tasks, results, skipped, status, budget.spent_usd)
    ws.storage.write_bytes(
        calibration_key(plan.run_id, "result.json"), canonical_json(result.model_dump(mode="json"))
    )
    return result


def _run_wave(runner: Runner, requests: Sequence[RunRequest]) -> list[RolloutResult]:
    if not requests:
        return []
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        batches = list(pool.map(runner.run, requests))
    return [r for batch in batches for r in batch]


def _summarize(
    ws: "Workspace",
    plan: CalibrationPlan,
    profile: TargetProfile,
    tasks: Sequence[tuple[VariantSpec, Task, float]],
    results: Sequence[RolloutResult],
    skipped: dict[str, str],
    status: CalibrationStatus,
    cost: float,
) -> CalibrationResult:
    specs = {task.task_id: spec for spec, task, _ in tasks}
    mine = [r for r in results if r.task_id in specs]
    usable = [r for r in mine if r.usable_for_learning]
    theta: tuple[float, float] | None = None
    state_key = None
    if usable:
        model = ws.difficulty_model(seed=derive_seed(plan.seed, "calibrate", "difficulty"))
        model.advance(plan.policy_version, 0, new_chain=True)
        model.observe(usable, specs)
        model.refit()
        theta = model.ability(plan.policy_version)
        state_key = calibration_key(plan.run_id, "model.json")
        ws.storage.write_bytes(state_key, canonical_json(model.state_dict()))
    summaries = []
    for spec, task, elapsed in tasks:
        rs = [r for r in mine if r.task_id == task.task_id]
        ok = [r.reward for r in rs if r.usable_for_learning and r.reward is not None]
        summaries.append(
            CalibrationTaskSummary(
                task_id=task.task_id,
                variant_id=spec.variant_id,
                repo_id=spec.repo_id,
                family=spec.family,
                n_units=len(spec.unit_ids),
                rollouts=len(rs),
                usable=sum(r.usable_for_learning for r in rs),
                mean_reward=sum(ok) / len(ok) if ok else None,
                materialize_s=elapsed,
            )
        )
    return CalibrationResult(
        run_id=plan.run_id,
        profile_id=profile.profile_id,
        provider=profile.provider,
        model=profile.model,
        policy_version=plan.policy_version,
        preset=plan.preset,
        status=status,
        theta_mean=theta[0] if theta else None,
        theta_sd=theta[1] if theta else None,
        n_tasks_planned=plan.n_tasks,
        n_rollouts=len(mine),
        n_usable=len(usable),
        n_infra_errors=len(mine) - len(usable),
        cost_usd=cost,
        budget_usd=plan.budget_usd,
        tasks=summaries,
        skipped=dict(sorted(skipped.items())),
        trajectories_prefix=f"trajectories/{plan.run_id}/",
        model_state_key=state_key,
    )
