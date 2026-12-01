"""Materialized task and gate results (``docs/02`` §4.4, ``docs/11`` §1)."""

from typing import Literal

from pydantic import AwareDatetime, Field

from envloom.schemas._base import Knobs, Record, RewardMode, VersionedRecord

__all__ = ["GateResult", "Task", "TaskResources", "TaskStatus"]

TaskStatus = Literal["valid", "invalid", "retired"]


class GateResult(Record):
    """Outcome of one validation gate on one task."""

    name: str
    passed: bool
    details_ref: str | None = None
    duration_s: float = Field(default=0.0, ge=0.0)


class TaskResources(Record):
    """Resource limits written into the Harbor task."""

    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    timeout_agent_s: int = Field(default=10800, ge=1)
    timeout_verifier_s: int = Field(default=1200, ge=1)


class Task(VersionedRecord):
    """Catalog record of a materialized, content-addressed Harbor task directory."""

    task_id: str = Field(pattern=r"^t-[0-9a-f]{16}$")
    variant_id: str = Field(pattern=r"^vs-[0-9a-f]{16}$")
    path: str
    materialized_at: AwareDatetime
    builder_version: str
    gates: list[GateResult] = Field(default_factory=list)
    status: TaskStatus = "valid"
    units: list[str]
    knobs: Knobs = Field(default_factory=dict)
    reward_modes: list[RewardMode] = Field(default_factory=lambda: ["binary"])
    resources: TaskResources = Field(default_factory=TaskResources)
    instruction_sha256: str
    verifier_sha256: str
