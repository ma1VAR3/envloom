"""Batch generation: ``n`` calibrated, in-band tasks for a fixed model (``docs/17`` §1, D-34).

Batch generation is offline calibration packaged as one call (``ws.generate``). It reuses the
whole online machinery: a dedicated session ``generate-<run_id>`` whose "trainer" is envloom's
rollout runner and whose policy never changes (one version, ``profile:<profile_id>``, started
from ``ws.calibrated_ability`` when the profile was calibrated before). Each round the teacher
proposes a batch, the runner rolls out one group per task, the session's difficulty model learns,
and the loop stops when ``n`` built tasks are **confidently in the band** or the budget is spent.

**Confidently in the band [DEFAULT]:** the model's 90% interval of the task's pass probability
lies inside the band widened by ``margin`` (default 0.1) on each side, clipped to [0, 1]. With the
default band (0.25, 0.75) that is a 90% interval inside [0.15, 0.85]. The interval comes from the
unit-level model, so a task counts once its units and knobs are well measured, even if it was
rolled out rarely itself.

Everything is resumable and replayable: the session log records every proposal and result
(``envloom replay``), the plan is stored write-once under ``generations/<run_id>/plan.json``, and
calling ``ws.generate(..., run_id=<id>)`` again continues the same session.
"""

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import Field, JsonValue

from envloom.config.models import Goal
from envloom.errors import BudgetExceededError, ConfigError
from envloom.ids import canonical_json, make_session_id
from envloom.jobs.base import JobHandle, JobReporter
from envloom.reports.cost import enforce_budget
from envloom.runner.base import Runner
from envloom.runner.budget import RolloutBudget
from envloom.schemas._base import Probability, Record, VersionedRecord
from envloom.schemas.profile import TargetProfile
from envloom.schemas.variant import VariantSpec
from envloom.session.core import OnlineSession
from envloom.session.driver import estimate_batch_cost, run_batch
from envloom.teacher.base import TeacherFactory

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "DEFAULT_MARGIN",
    "GENERATIONS_PREFIX",
    "GeneratePlan",
    "GenerateResult",
    "GeneratedTask",
    "confident_tasks",
    "generation_key",
    "make_generation_id",
    "run_generate",
    "start_generate",
]

_log = logging.getLogger(__name__)

#: Storage prefix of batch-generation runs.
GENERATIONS_PREFIX = "generations/"
#: Band widening for "confidently in the band" [DEFAULT].
DEFAULT_MARGIN = 0.1
#: Seconds ``next_batch`` waits for the tasks it selected (generation builds on demand).
_BUILD_WAIT_S = 1800.0

GenerateStatus = Literal["completed", "budget_exhausted", "max_rounds", "no_tasks", "cancelled"]


def make_generation_id() -> str:
    """A new, time-sortable generation run ID ``g-<ULID>``."""
    return "g-" + make_session_id()[2:]


def generation_key(run_id: str, name: str) -> str:
    """Storage key of a run's file (``plan.json``, ``result.json``)."""
    return f"{GENERATIONS_PREFIX}{run_id}/{name}"


class GeneratePlan(VersionedRecord):
    """A batch-generation run's parameters; stored at ``generations/<run_id>/plan.json``."""

    run_id: str = Field(pattern=r"^g-[0-9A-Z]{26}$")
    profile_id: str
    n: int = Field(ge=1)
    band: tuple[Probability, Probability]
    margin: Probability = DEFAULT_MARGIN
    goal: Goal
    families: list[str] | None = None
    budget_usd: float = Field(ge=0.0)
    rollouts_per_task: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    max_rounds: int = Field(ge=1)
    seed: int = Field(ge=0)

    @property
    def session_name(self) -> str:
        """Name of the run's session."""
        return f"generate-{self.run_id}"

    @property
    def policy_version(self) -> str:
        """The fixed policy version (shared with the profile's calibration runs)."""
        return f"profile:{self.profile_id}"

    def effective_band(self) -> tuple[float, float]:
        """The band widened by ``margin``, clipped to [0, 1]."""
        return max(self.band[0] - self.margin, 0.0), min(self.band[1] + self.margin, 1.0)


class GeneratedTask(Record):
    """A generated task with its difficulty estimate for the profile."""

    task_id: str
    ref: str
    """Storage key of the Harbor task directory (``tasks/<task_id>``)."""
    variant_id: str
    repo_id: str
    family: str
    n_units: int = Field(ge=1)
    knobs: dict[str, JsonValue]
    p_mean: Probability
    p_ci90: tuple[Probability, Probability]
    rollouts: int = Field(ge=0)
    """Usable rollouts of this task in this run."""
    mean_reward: float | None = None
    """Observed mean reward of those rollouts."""


class GenerateResult(VersionedRecord):
    """Outcome of a batch-generation run (``ws.generate(...).wait()`` returns it as JSON)."""

    run_id: str
    profile_id: str
    session_id: str
    session_name: str
    policy_version: str
    status: GenerateStatus
    n_requested: int
    band: tuple[float, float]
    effective_band: tuple[float, float]
    tasks: list[GeneratedTask]
    """Up to ``n`` confidently in-band tasks, closest to the band center first."""
    n_confident: int
    rounds: int
    rollouts: int
    cost_usd: float
    budget_usd: float
    ability: tuple[float, float]
    """Posterior (mean, sd) of the profile's ability at the end."""


def confident_tasks(session: OnlineSession, plan: GeneratePlan) -> list[tuple[str, VariantSpec]]:
    """Built training tasks of the session whose 90% interval lies in the widened band.

    Sorted by distance of ``p_mean`` to the band center, then task ID.
    """
    engine = session.engine
    training = set(engine.manifest.training_repos)
    items = sorted(
        (tid, spec) for tid, spec in engine.state.specs.items() if spec.repo_id in training
    )
    if plan.families is not None:
        items = [(t, s) for t, s in items if s.family in plan.families]
    if not items:
        return []
    preds = engine.model.predict_many([s for _, s in items], plan.policy_version)
    lo, hi = plan.effective_band()
    center = 0.5 * (plan.band[0] + plan.band[1])
    keep = [
        (abs(p.p_mean - center), tid, spec)
        for (tid, spec), p in zip(items, preds, strict=True)
        if lo <= p.p_ci90[0] and p.p_ci90[1] <= hi
    ]
    return [(tid, spec) for _, tid, spec in sorted(keep, key=lambda k: (k[0], k[1]))]


def _session_overrides(plan: GeneratePlan) -> dict[str, object]:
    teacher: dict[str, object] = {
        "band": list(plan.band),
        "group_size": plan.rollouts_per_task,
        "holdout": {"probes": 0},
        # Build exactly what is selected and wait for it: no speculative prefetch, so a run
        # never pays for tasks it does not roll out, and readiness never depends on timing.
        "prefetch": {"per_repo": 0, "max_wait_s": _BUILD_WAIT_S},
    }
    if plan.families is not None:
        teacher["families_mix"] = dict.fromkeys(plan.families, 1.0)
    return {
        "goal": plan.goal,
        "teacher": teacher,
        "session": {"budgets": {"max_cost_usd": plan.budget_usd}},
    }


def _open(ws: "Workspace", plan: GeneratePlan, teacher: TeacherFactory | None) -> OnlineSession:
    calibrated = ws.calibrated_ability(plan.profile_id)
    prior = calibrated.prior() if calibrated is not None else None
    return ws.session(
        plan.session_name,
        config=_session_overrides(plan),
        seed=plan.seed,
        policy_version=plan.policy_version,
        teacher=teacher,
        ability_prior=prior,
    )


def _summaries(
    ws: "Workspace", session: OnlineSession, plan: GeneratePlan, chosen: Sequence[str]
) -> tuple[list[GeneratedTask], int, float]:
    mine = [
        r
        for r in ws.catalog.list_rollouts(policy_version=plan.policy_version)
        if r.rollout_id.startswith(session.session_id + ".")
    ]
    cost = sum(r.usage.cost_usd or 0.0 for r in mine)
    engine = session.engine
    specs = [engine.state.specs[t] for t in chosen]
    preds = engine.model.predict_many(specs, plan.policy_version) if specs else []
    out = []
    for task_id, spec, pred in zip(chosen, specs, preds, strict=True):
        rewards = [
            r.reward
            for r in mine
            if r.task_id == task_id and r.usable_for_learning and r.reward is not None
        ]
        out.append(
            GeneratedTask(
                task_id=task_id,
                ref=f"tasks/{task_id}",
                variant_id=spec.variant_id,
                repo_id=spec.repo_id,
                family=spec.family,
                n_units=len(spec.unit_ids),
                knobs=dict(spec.knobs),
                p_mean=pred.p_mean,
                p_ci90=pred.p_ci90,
                rollouts=len(rewards),
                mean_reward=sum(rewards) / len(rewards) if rewards else None,
            )
        )
    return out, len(mine), cost


def run_generate(
    ws: "Workspace",
    plan: GeneratePlan,
    profile: TargetProfile,
    *,
    runner: Runner,
    teacher: TeacherFactory | None = None,
    reporter: JobReporter | None = None,
) -> GenerateResult:
    """Run (or resume) a batch generation; see the module docstring.

    Before each round the runner's upper cost estimate for the batch must fit the remaining
    budget; spending is counted from the rollouts' reported ``usage.cost_usd`` (the session's
    ``max_cost_usd`` budget is the same number).
    """
    if profile.profile_id != plan.profile_id:
        raise ConfigError(f"plan is for {plan.profile_id!r}, profile is {profile.profile_id!r}")
    session = _open(ws, plan, teacher)
    status: GenerateStatus = "max_rounds"
    empty_rounds = 0
    try:
        spent = session.status().counts.cost_usd
        budget = RolloutBudget(plan.budget_usd, spent_usd=spent)
        while True:
            confident = confident_tasks(session, plan)
            if reporter is not None:
                reporter.progress(
                    min(len(confident), plan.n), plan.n, f"{len(confident)} tasks in band"
                )
            if len(confident) >= plan.n:
                status = "completed"
                break
            if reporter is not None and reporter.cancelled:
                status = "cancelled"
                break
            if session.engine.session_state == "exhausted":
                status = "budget_exhausted"
                break
            if session.engine.state.counters["proposals"] >= plan.max_rounds:
                status = "max_rounds"
                break
            estimate = estimate_batch_cost(runner, profile, plan.rollouts_per_task, plan.batch_size)
            if estimate is not None and not budget.fits(estimate[1]):
                _log.info(
                    "generation %s: stopping, $%.4f spent and the next round may cost up to "
                    "$%.4f (budget $%.2f)",
                    plan.run_id,
                    budget.spent_usd,
                    estimate[1],
                    plan.budget_usd,
                )
                status = "budget_exhausted"
                break
            step = run_batch(session, runner, profile, plan.batch_size)
            budget.add(step.cost_usd)
            if not step.results:
                empty_rounds += 1
                if empty_rounds >= 2:
                    status = "no_tasks"
                    break
            else:
                empty_rounds = 0
        chosen = [tid for tid, _ in confident_tasks(session, plan)]
        n_confident = len(chosen)
        tasks, n_rollouts, cost = _summaries(ws, session, plan, chosen[: plan.n])
        mean, sd = session.engine.model.ability(plan.policy_version)
        result = GenerateResult(
            run_id=plan.run_id,
            profile_id=plan.profile_id,
            session_id=session.session_id,
            session_name=plan.session_name,
            policy_version=plan.policy_version,
            status=status,
            n_requested=plan.n,
            band=(plan.band[0], plan.band[1]),
            effective_band=plan.effective_band(),
            tasks=tasks,
            n_confident=n_confident,
            rounds=session.status().counts.proposals,
            rollouts=n_rollouts,
            cost_usd=cost,
            budget_usd=plan.budget_usd,
            ability=(mean, sd),
        )
    finally:
        session.close()
    ws.storage.write_bytes(
        generation_key(plan.run_id, "result.json"), canonical_json(result.model_dump(mode="json"))
    )
    _log.info(
        "generation %s: %s, %d of %d tasks in band after %d rollouts ($%.4f)",
        plan.run_id,
        status,
        len(tasks),
        plan.n,
        n_rollouts,
        cost,
    )
    return result


def start_generate(
    ws: "Workspace",
    profile: TargetProfile,
    n: int,
    *,
    band: tuple[float, float] | None = None,
    goal: Goal | None = None,
    families: Sequence[str] | None = None,
    budget_usd: float | None = None,
    rollouts_per_task: int | None = None,
    batch_size: int | None = None,
    max_rounds: int | None = None,
    margin: float = DEFAULT_MARGIN,
    runner: Runner | None = None,
    teacher: TeacherFactory | None = None,
    run_id: str | None = None,
    force: bool = False,
) -> JobHandle:
    """Check the budget, store the plan and submit a batch-generation job (``ws.generate``).

    Passing the ``run_id`` of an earlier run resumes it with its stored plan (the other
    arguments, except ``runner`` and ``teacher``, are then ignored).

    Raises:
        ConfigError: Without a budget, or for an invalid plan.
        BudgetExceededError: If the upper estimate of ``n`` tasks exceeds the budget, or the
            profile's prices are unknown, and ``force`` is false.
    """
    from envloom.workspace.offline import build_runner, estimate_workspace_cost

    key = generation_key(run_id, "plan.json") if run_id is not None else None
    if key is not None and ws.storage.exists(key):
        plan = GeneratePlan.model_validate_json(ws.storage.read_bytes(key))
    else:
        if budget_usd is None:
            raise ConfigError("batch generation needs a budget: pass budget_usd")
        cfg = ws.config
        group = rollouts_per_task or cfg.calibration.rollouts_per_task
        size = batch_size or min(max(n, 1), 16)
        plan = GeneratePlan(
            run_id=run_id or make_generation_id(),
            profile_id=profile.profile_id,
            n=n,
            band=band or cfg.teacher.band,
            margin=margin,
            goal=goal or cfg.goal,
            families=sorted(families) if families is not None else None,
            budget_usd=budget_usd,
            rollouts_per_task=group,
            batch_size=size,
            max_rounds=max_rounds or max(20, 4 * math.ceil(n / size)),
            seed=cfg.seed,
        )
        estimate = estimate_workspace_cost(
            ws,
            "generate",
            profile=profile,
            n_tasks=plan.n,
            rollouts_per_task=plan.rollouts_per_task,
            families=plan.families,
            budget_usd=plan.budget_usd,
        )
        if not estimate.complete and not force:
            raise BudgetExceededError(
                f"unknown prices for {profile.model!r}: set pricing in the profile or pass "
                "force=True (the budget is then enforced on reported costs only)"
            )
        enforce_budget(estimate, force=force)
        ws.storage.write_bytes(
            generation_key(plan.run_id, "plan.json"), canonical_json(plan.model_dump(mode="json"))
        )
    used = runner or build_runner(ws, budget=RolloutBudget(plan.budget_usd))

    def job(reporter: JobReporter) -> JsonValue:
        result = run_generate(ws, plan, profile, runner=used, teacher=teacher, reporter=reporter)
        dumped: JsonValue = result.model_dump(mode="json")
        return dumped

    _log.info(
        "generation %s of %s: %d tasks in %s, budget $%.2f",
        plan.run_id,
        plan.profile_id,
        plan.n,
        plan.band,
        plan.budget_usd,
    )
    return ws.run_job("generate", job)
