"""Rollouts through the Harbor CLI (``docs/08`` §5, spike S1).

:class:`HarborRunner` runs ``harbor run`` (pinned version, invoked through ``uvx``) on one task
directory and turns each trial into a :class:`~envloom.schemas.rollout.RolloutResult`. The free
``oracle`` and ``nop`` agents serve the validation gates. A :class:`TargetProfile` selects a real
agent and model for offline calibration; those runs cost money and are never made by default tests.

Credentials for real agents reach Harbor only through ``--env-file`` (a path the user configures)
or the process environment. envloom never reads that file.
"""

import json
import logging
import os
import subprocess
import tomllib
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from envloom.errors import SandboxError
from envloom.ids import make_task_id
from envloom.runner.base import RunRequest
from envloom.schemas._base import InfraErrorKind
from envloom.schemas.profile import TargetProfile
from envloom.schemas.rollout import RolloutResult, RolloutUnit, Usage
from envloom.schemas.verifier import VerifierOutput

__all__ = ["ENV_FILE_VAR", "HarborRunner", "classify_harbor_exception"]

logger = logging.getLogger(__name__)

#: Environment variable naming the ``.env`` file passed to Harbor for real agents.
ENV_FILE_VAR = "ENVLOOM_HARBOR_ENV_FILE"

#: Harbor exception types that mean the *infrastructure* failed, not the agent (D-18).
_AGENT_FAULTS = frozenset({"AgentTimeoutError", "NonZeroAgentExitCodeError"})

#: Rough per-rollout token bounds used by cost dry-runs when nothing better is known [DEFAULT].
_TOKENS_LOW = (50_000, 5_000)
_TOKENS_HIGH = (2_000_000, 60_000)

Exec = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _default_exec(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


class HarborRunner:
    """:class:`~envloom.runner.base.Runner` that shells out to ``harbor run`` (no shell involved).

    Args:
        jobs_dir: Directory where Harbor writes job results.
        harbor_version: Pinned Harbor version (``harbor.version`` in config).
        env: Harbor environment type (``docker`` locally, or a cloud provider).
        env_file: ``.env`` file with provider keys for real agents; defaults to the path in
            ``$ENVLOOM_HARBOR_ENV_FILE``. Never read by envloom.
        uvx: The ``uvx`` executable used to run the pinned Harbor.
        n_concurrent: Concurrent trials per job.
        overhead_s: Time allowed on top of task timeouts for builds and verification.
        exec_fn: Injected process runner (tests).
    """

    def __init__(
        self,
        jobs_dir: Path,
        *,
        harbor_version: str = "0.27.0",
        env: str = "docker",
        env_file: Path | None = None,
        uvx: str = "uvx",
        n_concurrent: int = 4,
        overhead_s: float = 1800.0,
        exec_fn: Exec | None = None,
    ) -> None:
        self.jobs_dir = jobs_dir
        self.harbor_version = harbor_version
        self.env = env
        env_path = env_file or (Path(p) if (p := os.environ.get(ENV_FILE_VAR)) else None)
        self.env_file = env_path
        self.uvx = uvx
        self.n_concurrent = n_concurrent
        self.overhead_s = overhead_s
        self._exec: Exec = exec_fn or _default_exec

    # ------------------------------------------------------------- commands
    def build_command(self, request: RunRequest, job_name: str, n: int | None = None) -> list[str]:
        """The full ``uvx … harbor run`` argument list for ``request``."""
        args = [
            self.uvx,
            "--from",
            f"harbor=={self.harbor_version}",
            "harbor",
            "run",
            "--path",
            str(request.task_dir),
            "--n-attempts",
            str(n or request.n),
            "--n-concurrent",
            str(self.n_concurrent),
            "--jobs-dir",
            str(self.jobs_dir),
            "--job-name",
            job_name,
            "--env",
            self.env,
            "--yes",
            "--quiet",
        ]
        agent = request.agent
        if isinstance(agent, TargetProfile):
            args += ["--agent", agent.agent, "--model", _model_slug(agent)]
            if agent.endpoint:
                args += ["--base-url", agent.endpoint]
            if self.env_file is not None:
                args += ["--env-file", str(self.env_file)]
        else:
            args += ["--agent", agent]
        timeout = request.timeout_s or (
            agent.limits.timeout_s if isinstance(agent, TargetProfile) else None
        )
        task_timeout = _task_agent_timeout(request.task_dir)
        if timeout is not None and task_timeout:
            args += ["--agent-timeout-multiplier", f"{timeout / task_timeout:.6g}"]
        return args

    # ------------------------------------------------------------------ run
    def run(self, request: RunRequest) -> list[RolloutResult]:
        """Run the request; trials with infrastructure errors are retried once.

        Raises:
            SandboxError: If Harbor cannot be started or produces no job directory.
        """
        results = self._run_once(request, request.n)
        failed = [r for r in results if r.infra_error]
        if failed:
            logger.warning("retrying %d trial(s) with infrastructure errors", len(failed))
            retried = self._run_once(request, len(failed))
            results = [r for r in results if not r.infra_error] + retried
        return results

    def _run_once(self, request: RunRequest, n: int) -> list[RolloutResult]:
        job_name = f"envloom-{uuid.uuid4().hex[:12]}"
        args = self.build_command(request, job_name, n)
        timeout = float(request.timeout_s or _task_agent_timeout(request.task_dir) or 3600)
        timeout = timeout * max(1, n // max(self.n_concurrent, 1) + 1) + self.overhead_s
        try:
            proc = self._exec(args, timeout)
        except FileNotFoundError as exc:
            raise SandboxError(f"cannot start Harbor via {self.uvx!r}; install uv") from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"harbor run timed out after {timeout:.0f}s") from exc
        job_dir = self.jobs_dir / job_name
        if not job_dir.is_dir():
            tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
            raise SandboxError(
                f"harbor run produced no job directory (exit {proc.returncode}):\n{tail}"
            )
        return parse_job(job_dir, task_id=make_task_id(request.task_dir), request=request)

    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """Zero for built-in agents; a token-bound range for priced profiles; else ``None``."""
        agent = request.agent
        if not isinstance(agent, TargetProfile):
            return (0.0, 0.0)
        price = agent.pricing
        if price.input_per_mtok is None or price.output_per_mtok is None:
            return None

        def cost(tokens: tuple[int, int]) -> float:
            assert price.input_per_mtok is not None and price.output_per_mtok is not None
            per = tokens[0] * price.input_per_mtok + tokens[1] * price.output_per_mtok
            return request.n * per / 1e6

        return (cost(_TOKENS_LOW), cost(_TOKENS_HIGH))


def parse_job(job_dir: Path, *, task_id: str, request: RunRequest) -> list[RolloutResult]:
    """Convert every trial directory of a Harbor job into a rollout result (sorted by trial)."""
    results = []
    for result_file in sorted(job_dir.glob("*/result.json")):
        results.append(parse_trial(result_file.parent, task_id=task_id, request=request))
    return results


def parse_trial(trial_dir: Path, *, task_id: str, request: RunRequest) -> RolloutResult:
    """Convert one Harbor trial directory into a :class:`RolloutResult`.

    Reward comes from ``verifier/units.json`` when present (the envloom verifier contract), else
    from Harbor's ``verifier_result.rewards``. Infrastructure errors (D-18): Harbor exceptions
    other than agent faults, a missing verifier result, or ``infra_error`` in ``units.json``.
    """
    data: dict[str, Any] = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    policy = request.policy_version
    rollout_id = f"{trial_dir.parent.name}/{trial_dir.name}"
    exception = data.get("exception_info") or None
    exc_type = str(exception.get("exception_type", "unknown")) if exception else None
    usage = _usage(data)
    infra_kind: InfraErrorKind | None = None
    if exc_type is not None and exc_type not in _AGENT_FAULTS:
        infra_kind = classify_harbor_exception(exc_type)
        logger.warning("trial %s: Harbor exception %s -> %s", rollout_id, exc_type, infra_kind)
    units_file = trial_dir / "verifier" / "units.json"
    verifier: VerifierOutput | None = None
    if units_file.exists():
        try:
            verifier = VerifierOutput.model_validate_json(units_file.read_text(encoding="utf-8"))
        except ValidationError:
            infra_kind = infra_kind or "verifier_crash"
    rewards = (data.get("verifier_result") or {}).get("rewards") or {}
    reward: float | None = None
    units: list[RolloutUnit] = []
    regressions = 0
    if verifier is not None:
        reward = verifier.reward
        units = [RolloutUnit(unit_id=u.unit_id, outcome=u.outcome) for u in verifier.units]
        regressions = verifier.regressions.count
        if verifier.infra_error:
            infra_kind = infra_kind or verifier.infra_error_kind or "other"
    elif "reward" in rewards:
        reward = float(rewards["reward"])
    elif infra_kind is None:
        infra_kind = "missing_output"
    if infra_kind is not None:
        reward = None
    return RolloutResult(
        task_id=task_id,
        policy_version=policy,
        rollout_id=rollout_id,
        reward=reward,
        units=units,
        regressions=regressions,
        infra_error=infra_kind is not None,
        infra_error_kind=infra_kind,
        usage=usage,
        trajectory_ref=str(trial_dir / "agent"),
        timestamp=_parse_time(data.get("finished_at")),
    )


#: Substrings of Harbor exception type names, in priority order, and their infra kind (D-18).
_HARBOR_KINDS: tuple[tuple[str, InfraErrorKind], ...] = (
    ("VerifierTimeout", "verifier_timeout"),
    ("Verifier", "verifier_crash"),
    ("RewardFile", "missing_output"),
    ("Pull", "image_pull"),
    ("Build", "image_build"),
    ("Image", "image_build"),
    ("EnvironmentStart", "sandbox_start"),
    ("Start", "sandbox_start"),
    ("Setup", "sandbox_start"),
    ("Memory", "resource_exhausted"),
    ("Network", "network"),
    ("Connection", "network"),
    ("RateLimit", "provider_error"),
    ("Api", "provider_error"),
    ("API", "provider_error"),
    ("Environment", "sandbox_lost"),
    ("Container", "sandbox_lost"),
    ("Sandbox", "sandbox_lost"),
)


def classify_harbor_exception(exc_type: str) -> InfraErrorKind:
    """Map a Harbor exception type name onto the fixed :data:`InfraErrorKind` vocabulary."""
    for needle, kind in _HARBOR_KINDS:
        if needle in exc_type:
            return kind
    return "other"


def _usage(data: dict[str, Any]) -> Usage:
    agent = data.get("agent_result") or {}
    wall = None
    start, end = _parse_time(data.get("started_at")), _parse_time(data.get("finished_at"))
    if start is not None and end is not None:
        wall = max((end - start).total_seconds(), 0.0)
    return Usage(
        input_tokens=agent.get("n_input_tokens"),
        output_tokens=agent.get("n_output_tokens"),
        cost_usd=agent.get("cost_usd"),
        wall_s=wall,
    )


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _model_slug(profile: TargetProfile) -> str:
    """LiteLLM-style ``provider/model`` slug Harbor expects (spike S1)."""
    if profile.model.startswith(f"{profile.provider}/"):
        return profile.model
    return f"{profile.provider}/{profile.model}"


def _task_agent_timeout(task_dir: Path) -> float | None:
    try:
        data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    value = data.get("agent", {}).get("timeout_sec")
    return float(value) if isinstance(value, int | float) and value > 0 else None
