"""The trajectory file format and its storage key convention (``docs/17`` §6 E-11).

A trajectory records what an agent saw and did in one rollout: the chat transcript sent to the
model and, per step, the command it ran with the command's outcome and the step's token usage.
It is written as canonical JSON to workspace storage at
``trajectories/<owner_id>/<rollout_id>.json`` (:func:`trajectory_key`), where ``owner_id`` is the
session ID or calibration run ID that produced it, and ``RolloutResult.trajectory_ref`` points at
that key. Trajectories produced elsewhere may live at any URI; envloom passes such references
through untouched.

Token-level data (token IDs, logprobs) is deliberately not part of the format: it belongs to the
trainer's sampler. Credentials never appear in a trajectory.
"""

import re
from typing import Literal

from pydantic import Field

from envloom.schemas._base import InfraErrorKind, Record, VersionedRecord
from envloom.schemas.rollout import RolloutUnit, Usage

__all__ = [
    "TRAJECTORY_PREFIX",
    "ExitReason",
    "Trajectory",
    "TrajectoryMessage",
    "TrajectoryStep",
    "is_trajectory_key",
    "trajectory_key",
]

#: Storage prefix of trajectories written by envloom.
TRAJECTORY_PREFIX = "trajectories/"

#: Allowed characters of ``owner_id`` and ``rollout_id`` in a trajectory key (one path segment).
_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}"
_KEY_RE = re.compile(rf"^trajectories/({_SEGMENT})/({_SEGMENT})\.json$")

#: Why an agent loop ended.
ExitReason = Literal[
    "submitted",
    "max_steps",
    "timeout",
    "context_limit",
    "format_errors",
    "budget",
    "infra_error",
]


def trajectory_key(owner_id: str, rollout_id: str) -> str:
    """The storage key ``trajectories/<owner_id>/<rollout_id>.json``.

    Raises:
        ValueError: If either part is not a single safe path segment.
    """
    key = f"{TRAJECTORY_PREFIX}{owner_id}/{rollout_id}.json"
    if not is_trajectory_key(key) or ".." in owner_id or ".." in rollout_id:
        raise ValueError(
            f"owner_id {owner_id!r} and rollout_id {rollout_id!r} must be single path segments "
            "of letters, digits and . _ : -"
        )
    return key


def is_trajectory_key(ref: str) -> bool:
    """Whether ``ref`` has the shape of an envloom-written trajectory key."""
    return _KEY_RE.match(ref) is not None


class TrajectoryMessage(Record):
    """One chat message as sent to (or received from) the model."""

    role: Literal["system", "user", "assistant"]
    content: str


class TrajectoryStep(Record):
    """One agent step: a model call and, if the reply held one, the command it ran."""

    index: int = Field(ge=0)
    message_index: int = Field(ge=0)
    """Index of the assistant reply of this step in :attr:`Trajectory.messages`."""
    command: str | None = None
    """The command parsed from the reply; ``None`` if the reply had no valid action."""
    exit_code: int | None = None
    timed_out: bool = False
    duration_s: float = Field(default=0.0, ge=0.0)
    """Wall-clock time of the command."""
    format_error: str | None = None
    """Why the reply was not a valid action (the observation then explains the format)."""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    finish_reason: str | None = None


class Trajectory(VersionedRecord):
    """One rollout's trajectory (see the module docstring for the storage convention)."""

    format: Literal["envloom-trajectory"] = "envloom-trajectory"
    rollout_id: str
    owner_id: str
    task_id: str = Field(pattern=r"^t-[0-9a-f]{16}$")
    policy_version: str
    harness: str
    """Agent harness name and version, e.g. ``envloom-bash/1``."""
    profile_id: str | None = None
    provider: str | None = None
    model: str | None = None
    messages: list[TrajectoryMessage] = Field(default_factory=list)
    """The full transcript: system prompt, task instruction, replies and observations."""
    steps: list[TrajectoryStep] = Field(default_factory=list)
    exit_reason: ExitReason
    usage: Usage = Field(default_factory=Usage)
    reward: float | None = None
    units: list[RolloutUnit] = Field(default_factory=list)
    regressions: int = Field(default=0, ge=0)
    infra_error_kind: InfraErrorKind | None = None
    infra_detail: str = ""
