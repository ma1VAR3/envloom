"""The built-in agent harness: rollouts on any :class:`SandboxBackend` (``docs/08`` §5, E-13).

:class:`AgentRunner` runs one rollout of a materialized task like this:

1. **Agent sandbox.** Start the repository base image (``ctx.repo_image``) with the task's CPU and
   memory limits and the network **off**, and copy the agent's view of ``/app`` into it (the
   emulated base tree plus the task overlay, then the overlay's deletions). That is exactly what
   building ``environment/Dockerfile`` would give, without an image build per task.
2. **Agent loop.** The model (any OpenAI-compatible endpoint, :mod:`envloom.llm.rollout`) is called
   from the host, never from inside the sandbox, so no credential enters it. Every reply must hold
   exactly one fenced ``bash`` block; the command runs in ``/app`` with a per-command timeout and
   its exit code and (truncated) output become the next user message. The loop ends when the model
   submits (``echo ENVLOOM_SUBMIT``), or at the step cap, the rollout timeout, the profile's context
   limit, too many malformed replies, or an exhausted budget.
3. **Verification.** The task's declared ``artifacts`` are copied out of the agent sandbox and the
   task's verifier runs in a **separate** sandbox through
   :func:`envloom.gates.harness.run_task_verifier`, exactly as the validation gates (and Harbor)
   do; ``units.json`` becomes the :class:`RolloutResult`.

Infrastructure failures (sandbox start/loss, provider errors after the provider's own HTTP
retries, a verifier that writes no valid ``units.json``) are classified with
:data:`InfraErrorKind`, retried once, and never scored as failures (D-18). Agent-caused endings
(step cap, timeout, context limit) are scored normally.

Each rollout yields a :class:`~envloom.schemas.trajectory.Trajectory`, stored at
``trajectories/<owner_id>/<rollout_id>.json`` when the request names an owner (E-11), and an
``llm_cost`` event (role ``rollout``, tier 0) with its tokens and cost.
"""

import logging
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from envloom.config.models import RunnerConfig
from envloom.errors import ConfigError, SandboxError, SandboxInfraError
from envloom.events.base import EventBus
from envloom.events.bus import new_event
from envloom.families.base import GateContext
from envloom.gates.harness import read_task_metadata, read_task_toml, run_task_verifier
from envloom.ids import canonical_json, make_task_id
from envloom.llm.base import LLMMessage, LLMUsage
from envloom.llm.providers import LLMProviderError
from envloom.llm.rollout import ROLLOUT_ROLE, PolicyModel
from envloom.materialize.overlay import (
    OVERLAY_DIR,
    OVERLAY_MANIFEST,
    OverlayManifest,
    emulate_base_tree,
)
from envloom.materialize.verifier_kit import apply_overlay
from envloom.reports.cost import PricingRunnerCostEstimator
from envloom.reports.pricing import PriceTable, default_price_table, resolve_pricing, token_cost_usd
from envloom.runner.base import RunRequest
from envloom.runner.budget import RolloutBudget
from envloom.sandbox.base import SandboxSession, SandboxSpec
from envloom.schemas._base import InfraErrorKind
from envloom.schemas.events import LLMCostEvent, LLMCostPayload
from envloom.schemas.profile import Pricing, TargetProfile
from envloom.schemas.rollout import RolloutResult, RolloutUnit, Usage
from envloom.schemas.trajectory import (
    ExitReason,
    Trajectory,
    TrajectoryMessage,
    TrajectoryStep,
    trajectory_key,
)
from envloom.schemas.verifier import VerifierOutput
from envloom.storage.base import Storage

__all__ = [
    "HARNESS",
    "SUBMIT_COMMAND",
    "SYSTEM_PROMPT",
    "AgentRunner",
    "ContextFactory",
    "PolicyFactory",
    "parse_action",
    "run_requests",
]

logger = logging.getLogger(__name__)

#: Harness name and version, recorded in every trajectory.
HARNESS = "envloom-bash/1"
#: The command that ends the agent loop.
SUBMIT_COMMAND = "echo ENVLOOM_SUBMIT"
_SUBMIT_TOKEN = "ENVLOOM_SUBMIT"
_APP = "/app"
#: Characters per token for the pre-call context estimate.
_CHARS_PER_TOKEN = 4
#: Extra sandbox lifetime on top of the rollout timeout (crash safety only).
_LIFETIME_MARGIN_S = 900.0
_ACTION_RE = re.compile(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", re.DOTALL)

SYSTEM_PROMPT = f"""\
You are an autonomous software engineer working in a sandboxed Linux container without internet \
access. The repository is in {_APP}, which is your working directory.

Every reply must contain exactly one shell command in a fenced code block, like this:

```bash
ls -la
```

The command runs with bash in {_APP}; its exit code and output are shown to you in the next \
message. Every command runs in a fresh shell, so `cd` and exported variables do not persist \
(chain commands with && instead). Do not start interactive programs or commands that never exit.

When you have finished the task, reply with exactly this command and nothing else:

```bash
{SUBMIT_COMMAND}
```
"""

ContextFactory = Callable[[str], AbstractContextManager[GateContext]]
"""Returns a gate context (sandbox, repository access, scratch space) for a family."""

PolicyFactory = Callable[[TargetProfile], PolicyModel]
"""Builds the policy model of a target profile (:func:`envloom.llm.build_policy_model`)."""


def parse_action(reply: str) -> tuple[str | None, str | None]:
    """The command in a model reply, or an error message explaining the expected format."""
    blocks = [b.strip() for b in _ACTION_RE.findall(reply)]
    if len(blocks) != 1:
        found = "no" if not blocks else str(len(blocks))
        return None, (
            f"Format error: your reply contained {found} fenced bash code blocks; exactly one "
            f"is required. To finish, reply with:\n\n```bash\n{SUBMIT_COMMAND}\n```"
        )
    if not blocks[0]:
        return None, "Format error: the bash code block was empty."
    return blocks[0], None


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    elided = len(text) - 2 * half
    return f"{text[:half]}\n[... {elided} characters elided ...]\n{text[-half:]}"


def _observation(exit_code: int | None, output: str, timed_out: bool, limit: int) -> str:
    head = "The command timed out and was killed." if timed_out else f"Exit code: {exit_code}"
    return f"{head}\nOutput:\n{_truncate(output, limit)}"


def _artifacts(toml: dict[str, Any]) -> list[str]:
    """Artifact paths below ``/app``, relative to it (the gates refuse any other kind)."""
    out = []
    for raw in toml.get("artifacts", []):
        path = str(raw)
        if path.startswith(_APP + "/"):
            out.append(path[len(_APP) + 1 :].rstrip("/"))
    return out


@dataclass(slots=True)
class _Task:
    """What the harness needs to know about one task directory."""

    task_dir: Path
    task_id: str
    family: str
    repo_id: str
    instruction: str
    artifacts: list[str]
    cpus: int
    memory_mb: int
    agent_timeout_s: float | None

    @classmethod
    def load(cls, task_dir: Path) -> "_Task":
        toml = read_task_toml(task_dir)
        meta = read_task_metadata(task_dir)
        env = toml.get("environment", {})
        agent = toml.get("agent", {})
        timeout = agent.get("timeout_sec")
        return cls(
            task_dir=task_dir,
            task_id=make_task_id(task_dir),
            family=str(meta["family"]),
            repo_id=str(meta["repo_id"]),
            instruction=(task_dir / "instruction.md").read_text(encoding="utf-8"),
            artifacts=_artifacts(toml),
            cpus=int(env.get("cpus", 2)),
            memory_mb=int(env.get("memory_mb", 4096)),
            agent_timeout_s=float(timeout) if isinstance(timeout, int | float) else None,
        )


class _InfraFailureError(Exception):
    """Ends a rollout as an infrastructure error."""

    def __init__(self, kind: InfraErrorKind, detail: str) -> None:
        super().__init__(detail)
        self.kind: InfraErrorKind = kind
        self.detail = detail


class _BudgetStopError(_InfraFailureError):
    """Ends a rollout because the budget is exhausted (reported as infra, never retried)."""

    def __init__(self) -> None:
        super().__init__("other", "budget exhausted; rollout stopped before its next model call")


@dataclass(slots=True)
class _Attempt:
    """Mutable state of one rollout while it runs."""

    messages: list[TrajectoryMessage] = field(default_factory=list)
    steps: list[TrajectoryStep] = field(default_factory=list)
    exit_reason: ExitReason = "submitted"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    infra_kind: InfraErrorKind | None = None
    infra_detail: str = ""

    def add_cost(self, cost: float | None) -> None:
        if cost is not None:
            self.cost_usd = (self.cost_usd or 0.0) + cost


class AgentRunner:
    """:class:`~envloom.runner.base.Runner` with the built-in bash agent (see the module docstring).

    Args:
        contexts: Gate context per family (``Workspace.context``); gives the sandbox backend,
            repository files and scratch space.
        policy_factory: Builds a profile's policy model (required for profile agents).
        config: Runner settings (``runner:`` in config).
        storage: Workspace storage for trajectories (``None``: not stored).
        events: Bus receiving one ``llm_cost`` event per model rollout.
        budget: Shared budget; rollouts stop calling the model once it is exhausted.
        prices: Price table for calls whose provider reports no cost (default: packaged table).
        max_concurrency: Rollouts at once (default: ``config.max_concurrency``).
    """

    def __init__(
        self,
        contexts: ContextFactory,
        *,
        policy_factory: PolicyFactory | None = None,
        config: RunnerConfig | None = None,
        storage: Storage | None = None,
        events: EventBus | None = None,
        budget: RolloutBudget | None = None,
        prices: PriceTable | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        self._contexts = contexts
        self._policy_factory = policy_factory
        self.config = config or RunnerConfig()
        self._storage = storage
        self._events = events
        self.budget = budget or RolloutBudget(None)
        self._prices = prices or default_price_table()
        self._estimator = PricingRunnerCostEstimator(self._prices)
        self._slots = threading.BoundedSemaphore(max_concurrency or self.config.max_concurrency)
        self._models: dict[str, PolicyModel] = {}
        self._models_lock = threading.Lock()

    # ------------------------------------------------------------------ Runner protocol
    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """(low, high) dollar cost from the price table and token assumptions (``docs/11`` §4)."""
        return self._estimator.estimate_cost_usd(request)

    def run(self, request: RunRequest) -> list[RolloutResult]:
        """Run ``request.n`` rollouts (concurrently, up to the runner's limit).

        Rollouts ending in an infra error are retried once with the same rollout ID (the retry's
        trajectory replaces the first one); a rollout stopped by the budget is not retried.

        Raises:
            ConfigError: If a profile agent is requested without a policy factory, or the
                provider is misconfigured (e.g. a missing API key).
        """
        task = _Task.load(request.task_dir)
        ids = request.rollout_ids or [
            f"{task.task_id}-{uuid.uuid4().hex[:12]}" for _ in range(request.n)
        ]
        if isinstance(request.agent, TargetProfile):
            self._policy(request.agent)  # fail fast on configuration errors
        if len(ids) == 1:
            return [self._run_with_retry(task, request, ids[0])]
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            return list(pool.map(lambda rid: self._run_with_retry(task, request, rid), ids))

    # ------------------------------------------------------------------ internals
    def _policy(self, profile: TargetProfile) -> PolicyModel:
        if self._policy_factory is None:
            raise ConfigError("AgentRunner needs a policy_factory to run target profiles")
        with self._models_lock:
            model = self._models.get(profile.profile_id)
            if model is None:
                model = self._policy_factory(profile)
                self._models[profile.profile_id] = model
            return model

    def _run_with_retry(self, task: _Task, request: RunRequest, rollout_id: str) -> RolloutResult:
        result = self._run_slot(task, request, rollout_id)
        if result.infra_error and not self.budget.exhausted:
            logger.warning(
                "rollout %s: infra error %s; retrying once", rollout_id, result.infra_error_kind
            )
            result = self._run_slot(task, request, rollout_id)
        return result

    def _run_slot(self, task: _Task, request: RunRequest, rollout_id: str) -> RolloutResult:
        with self._slots:
            return self._run_one(task, request, rollout_id)

    def _run_one(self, task: _Task, request: RunRequest, rollout_id: str) -> RolloutResult:
        started = time.monotonic()
        state = _Attempt()
        agent = request.agent
        profile = agent if isinstance(agent, TargetProfile) else None
        verdict = None
        with self._contexts(task.family) as ctx:
            work = Path(tempfile.mkdtemp(prefix="rollout-", dir=ctx.scratch_dir))
            try:
                fetched = work / "artifacts"
                try:
                    self._agent_phase(task, request, ctx, work, fetched, state)
                except _InfraFailureError as exc:
                    state.exit_reason = (
                        "budget" if isinstance(exc, _BudgetStopError) else "infra_error"
                    )
                    state.infra_kind, state.infra_detail = exc.kind, exc.detail
                if state.infra_kind is None:
                    verdict = self._verify(task, ctx, fetched, state)
            finally:
                shutil.rmtree(work, ignore_errors=True)
        wall = time.monotonic() - started
        usage = Usage(
            steps=len(state.steps),
            input_tokens=state.input_tokens if profile else None,
            output_tokens=state.output_tokens if profile else None,
            wall_s=wall,
            cost_usd=state.cost_usd if profile else 0.0,
        )
        reward = None if state.infra_kind or verdict is None else verdict.reward
        units = (
            [RolloutUnit(unit_id=u.unit_id, outcome=u.outcome) for u in verdict.units]
            if verdict is not None and state.infra_kind is None
            else []
        )
        regressions = verdict.regressions.count if verdict is not None else 0
        ref = None
        if request.owner_id is not None and self._storage is not None:
            ref = trajectory_key(request.owner_id, rollout_id)
            trajectory = Trajectory(
                rollout_id=rollout_id,
                owner_id=request.owner_id,
                task_id=task.task_id,
                policy_version=request.policy_version,
                harness=HARNESS if profile else f"builtin:{agent}",
                profile_id=profile.profile_id if profile else None,
                provider=profile.provider if profile else None,
                model=profile.model if profile else None,
                messages=state.messages,
                steps=state.steps,
                exit_reason=state.exit_reason,
                usage=usage,
                reward=reward,
                units=units,
                regressions=regressions if state.infra_kind is None else 0,
                infra_error_kind=state.infra_kind,
                infra_detail=state.infra_detail[-2000:],
            )
            self._storage.write_bytes(ref, canonical_json(trajectory.model_dump(mode="json")))
        if profile is not None:
            self._emit_cost(profile, task, rollout_id, state)
        return RolloutResult(
            task_id=task.task_id,
            policy_version=request.policy_version,
            rollout_id=rollout_id,
            group_id=request.group_id,
            reward=reward,
            units=units,
            regressions=regressions if state.infra_kind is None else 0,
            infra_error=state.infra_kind is not None,
            infra_error_kind=state.infra_kind,
            usage=usage,
            is_eval_only=request.is_eval_only,
            trajectory_ref=ref,
            timestamp=datetime.now(UTC),
        )

    # ------------------------------------------------------------------ agent phase
    def _agent_phase(
        self,
        task: _Task,
        request: RunRequest,
        ctx: GateContext,
        work: Path,
        fetched: Path,
        state: _Attempt,
    ) -> None:
        agent = request.agent
        timeout = self._timeout(task, request)
        tree = work / "app"
        manifest = task.task_dir / "environment" / OVERLAY_MANIFEST
        emulate_base_tree(ctx, task.repo_id, tree)
        deletions: list[str] = []
        if manifest.is_file():
            apply_overlay(manifest, task.task_dir / "environment" / OVERLAY_DIR, tree)
            deletions = OverlayManifest.model_validate_json(manifest.read_text("utf-8")).delete
        try:
            image = ctx.repo_image(task.repo_id)
        except SandboxInfraError as exc:
            raise _InfraFailureError(exc.kind, str(exc)) from None
        except SandboxError as exc:
            raise _InfraFailureError("image_build", str(exc)) from None
        spec = SandboxSpec(
            image=image,
            cpus=task.cpus,
            memory_mb=task.memory_mb,
            network=False,
            max_lifetime_s=timeout + _LIFETIME_MARGIN_S,
        )
        try:
            session = ctx.sandbox.start(spec)
        except SandboxInfraError as exc:
            raise _InfraFailureError(exc.kind, str(exc)) from None
        with session:
            try:
                session.put(tree, _APP)
            except SandboxInfraError as exc:
                raise _InfraFailureError(exc.kind, str(exc)) from None
            if deletions:
                self._exec(session, ["rm", "-rf", "--", *deletions], timeout_s=120.0)
            if isinstance(agent, TargetProfile):
                self._agent_loop(task, agent, session, timeout, state)
            elif agent == "oracle":
                self._oracle(task, session, state)
            for rel in task.artifacts:
                try:
                    session.get(f"{_APP}/{rel}", fetched / rel)
                except SandboxInfraError as exc:
                    raise _InfraFailureError(exc.kind, str(exc)) from None

    def _timeout(self, task: _Task, request: RunRequest) -> float:
        agent = request.agent
        limits = [float(request.timeout_s)] if request.timeout_s else []
        if isinstance(agent, TargetProfile):
            limits.append(float(agent.limits.timeout_s))
        if task.agent_timeout_s:
            limits.append(task.agent_timeout_s)
        return min(limits) if limits else 3600.0

    @staticmethod
    def _exec(
        session: SandboxSession, command: list[str], *, timeout_s: float, cwd: str = _APP
    ) -> tuple[int | None, str, bool, float]:
        result = session.exec(command, cwd=cwd, timeout_s=timeout_s)
        if result.infra_error is not None:
            raise _InfraFailureError(
                result.infra_error, result.infra_detail or result.stderr[-2000:]
            )
        return result.exit_code, result.stdout + result.stderr, result.timed_out, result.duration_s

    def _oracle(self, task: _Task, session: SandboxSession, state: _Attempt) -> None:
        """Run ``solution/solve.sh`` against ``/app`` (the gates' oracle, inside this sandbox)."""
        try:
            session.put(task.task_dir / "solution", "/solution")
        except SandboxInfraError as exc:
            raise _InfraFailureError(exc.kind, str(exc)) from None
        result = session.exec(
            ["bash", "solution/solve.sh"],
            cwd="/",
            env={"ENVLOOM_APP_DIR": _APP.lstrip("/")},
            timeout_s=600.0,
        )
        if result.infra_error is not None:
            raise _InfraFailureError(result.infra_error, result.infra_detail)
        state.steps.append(
            TrajectoryStep(
                index=0,
                message_index=0,
                command="bash solution/solve.sh",
                exit_code=result.exit_code,
                timed_out=result.timed_out,
                duration_s=result.duration_s,
            )
        )

    def _agent_loop(
        self,
        task: _Task,
        profile: TargetProfile,
        session: SandboxSession,
        timeout: float,
        state: _Attempt,
    ) -> None:
        cfg = self.config
        model = self._policy(profile)
        pricing = resolve_pricing(profile, self._prices)
        max_steps = profile.limits.max_steps or cfg.max_steps
        context_cap = profile.limits.max_context_tokens
        deadline = time.monotonic() + timeout
        state.messages = [
            TrajectoryMessage(role="system", content=SYSTEM_PROMPT),
            TrajectoryMessage(role="user", content=f"# Task\n\n{task.instruction}"),
        ]
        format_errors = 0
        while True:
            if len(state.steps) >= max_steps:
                state.exit_reason = "max_steps"
                return
            if time.monotonic() >= deadline:
                state.exit_reason = "timeout"
                return
            if self.budget.exhausted:
                raise _BudgetStopError
            prompt_tokens = sum(len(m.content) for m in state.messages) // _CHARS_PER_TOKEN
            max_tokens = cfg.max_tokens_per_step
            if context_cap is not None:
                room = context_cap - prompt_tokens
                if room < 256:
                    state.exit_reason = "context_limit"
                    return
                max_tokens = min(max_tokens, room)
            try:
                reply = model.chat(
                    [LLMMessage(role=m.role, content=m.content) for m in state.messages],
                    max_tokens=max_tokens,
                )
            except LLMProviderError as exc:
                raise _InfraFailureError("provider_error", str(exc)) from None
            cost = reply.usage.cost_usd
            if cost is None and pricing is not None:
                cost = _call_cost(pricing, reply.usage)
            state.input_tokens += reply.usage.input_tokens
            state.output_tokens += reply.usage.output_tokens
            state.add_cost(cost)
            self.budget.add(cost)
            state.messages.append(TrajectoryMessage(role="assistant", content=reply.text))
            step = TrajectoryStep(
                index=len(state.steps),
                message_index=len(state.messages) - 1,
                input_tokens=reply.usage.input_tokens,
                output_tokens=reply.usage.output_tokens,
                cache_read_tokens=reply.usage.cache_read_tokens,
                cost_usd=cost,
                finish_reason=reply.finish_reason,
            )
            command, error = parse_action(reply.text)
            if command is None:
                format_errors += 1
                state.steps.append(step.model_copy(update={"format_error": error}))
                if format_errors >= cfg.max_format_errors:
                    state.exit_reason = "format_errors"
                    return
                state.messages.append(TrajectoryMessage(role="user", content=str(error)))
                continue
            format_errors = 0
            if _SUBMIT_TOKEN in command:
                state.steps.append(step.model_copy(update={"command": command}))
                state.exit_reason = "submitted"
                return
            remaining = max(deadline - time.monotonic(), 1.0)
            code, output, timed_out, duration = self._exec(
                session,
                ["bash", "-c", command],
                timeout_s=min(cfg.command_timeout_s, remaining),
            )
            state.steps.append(
                step.model_copy(
                    update={
                        "command": command,
                        "exit_code": code,
                        "timed_out": timed_out,
                        "duration_s": duration,
                    }
                )
            )
            state.messages.append(
                TrajectoryMessage(
                    role="user",
                    content=_observation(code, output, timed_out, cfg.max_observation_chars),
                )
            )

    # ------------------------------------------------------------------ verification
    def _verify(
        self, task: _Task, ctx: GateContext, fetched: Path, state: _Attempt
    ) -> VerifierOutput | None:
        """Grade the agent's artifacts in a separate verifier sandbox (gates harness)."""

        def replace_artifacts(app: Path) -> None:
            for rel in task.artifacts:
                dst, src = app / rel, fetched / rel
                if dst.is_dir() and not dst.is_symlink():
                    shutil.rmtree(dst)
                elif dst.exists() or dst.is_symlink():
                    dst.unlink()
                if src.is_dir():
                    shutil.copytree(src, dst, symlinks=True)
                elif src.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

        try:
            run = run_task_verifier(task.task_dir, ctx, modify_app=replace_artifacts)
        except SandboxInfraError as exc:
            state.infra_kind, state.infra_detail = exc.kind, str(exc)
            state.exit_reason = "infra_error"
            return None
        except (SandboxError, OSError) as exc:
            state.infra_kind, state.infra_detail = "verifier_crash", str(exc)
            state.exit_reason = "infra_error"
            return None
        if run.output is None:
            error = run.error or "verifier produced no output"
            kind: InfraErrorKind = (
                "missing_output" if "no units.json" in error else "verifier_crash"
            )
            state.infra_kind, state.infra_detail = kind, error
            state.exit_reason = "infra_error"
            return None
        if run.output.infra_error:
            state.infra_kind = run.output.infra_error_kind or "other"
            state.infra_detail = "the verifier reported an infrastructure error"
            state.exit_reason = "infra_error"
            return None
        return run.output

    # ------------------------------------------------------------------ accounting
    def _emit_cost(
        self, profile: TargetProfile, task: _Task, rollout_id: str, state: _Attempt
    ) -> None:
        if self._events is None:
            return
        payload = LLMCostPayload(
            provider=profile.provider,
            model=profile.model,
            family=task.family,
            role=ROLLOUT_ROLE,
            tier=0,
            cache_key=rollout_id,
            from_cache=False,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            cache_read_tokens=sum(s.cache_read_tokens for s in state.steps),
            cost_usd=state.cost_usd,
            total_cost_usd=self.budget.spent_usd,
            budget_usd=self.budget.limit_usd,
        )
        self._events.publish(new_event(LLMCostEvent, payload))


def _call_cost(pricing: Pricing, usage: LLMUsage) -> float | None:
    """Cost of one call from the price table (long-prompt tiers by this call's prompt size)."""
    return token_cost_usd(
        pricing,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cache_read_tokens,
        prompt_tokens_per_call=usage.input_tokens,
    )


def run_requests(runner: AgentRunner, requests: Sequence[RunRequest]) -> list[RolloutResult]:
    """Run several requests concurrently (bounded by the runner's concurrency limit)."""
    if not requests:
        return []
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        batches = list(pool.map(runner.run, requests))
    return [r for batch in batches for r in batch]
