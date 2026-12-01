"""Exported packets and their manifest (``docs/02`` §4.8, ``docs/08`` §6)."""

from typing import Literal, Self

from pydantic import Field, model_validator

from envloom.schemas._base import Knobs, Probability, Record, VersionedRecord

__all__ = ["DifficultyEstimate", "LockEntry", "Lockfile", "ManifestEntry", "PacketInfo", "Split"]

Split = Literal["train", "val", "test"]


class DifficultyEstimate(Record):
    """Predicted pass rate of a task for one profile or policy version."""

    p_mean: Probability
    p_ci90: tuple[Probability, Probability]
    n_obs: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_interval(self) -> Self:
        lo, hi = self.p_ci90
        if not lo <= self.p_mean <= hi:
            raise ValueError("p_mean must lie inside p_ci90")
        return self


class ManifestEntry(VersionedRecord):
    """One line of a packet's ``manifest.jsonl``."""

    task_id: str
    variant_id: str
    repo_id: str
    family: str
    unit_ids: list[str]
    knobs: Knobs = Field(default_factory=dict)
    split: Split
    license_spdx: str
    difficulty: dict[str, DifficultyEstimate] = Field(default_factory=dict)
    siblings: dict[str, list[str]] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    cluster_id: str | None = None


class LockEntry(Record):
    """A task pinned by an export lockfile."""

    task_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Lockfile(VersionedRecord):
    """Exact task membership of a packet; its hash names the packet (D-13, D-22)."""

    export_name: str
    spec_sha256: str
    tasks: list[LockEntry]


class PacketInfo(VersionedRecord):
    """Contents of a packet's ``packet.json``."""

    packet_id: str = Field(pattern=r"^p-[a-z0-9-]+-[0-9a-f]{12}$")
    name: str
    lockfile_sha256: str
    tool_version: str
    model_snapshot: str | None = None
