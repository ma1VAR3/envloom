"""Unit schema: the smallest gradeable piece a family composes (``docs/02`` §4.2, ``docs/04``)."""

from typing import Literal

from pydantic import Field, JsonValue

from envloom.schemas._base import Record, VersionedRecord

__all__ = [
    "Locus",
    "Observability",
    "Provenance",
    "ReviewInfo",
    "Unit",
    "UnitSource",
    "UnitStatus",
]

Observability = Literal["visible", "hidden", "n/a"]
UnitSource = Literal["ast_mutation", "llm_authored", "history_revert", "imported", "other"]
UnitStatus = Literal["candidate", "validated", "rejected", "blacklisted"]
FeatureValue = float | int | str | bool


class Locus(Record):
    """Where a unit lives in the repository."""

    file: str
    qualname: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)


class Provenance(Record):
    """How a unit was produced; enough to reproduce it with the LLM cache."""

    generator: str
    seed_path: str
    llm_calls: list[str] = Field(default_factory=list)


class ReviewInfo(Record):
    """Human review state (``docs/11`` §3)."""

    state: Literal["none", "pending", "approved", "rejected"] = "none"
    reviewer: str | None = None
    note: str | None = None


class Unit(VersionedRecord):
    """Family-agnostic envelope of a unit.

    ``evidence`` holds the family-specific payload (e.g. killing tests and grounding for bugfix);
    ``features`` are the inputs to the difficulty prior (``docs/06`` §5).
    """

    unit_id: str = Field(pattern=r"^u-[0-9a-f]{12}$")
    repo_id: str
    repo_asset_version: str = Field(pattern=r"^ra-[0-9a-f]{12}$")
    family: str
    family_version: str
    kind: str
    locus: Locus | None = None
    exclusivity_keys: list[str] = Field(default_factory=list)
    observability: Observability = "n/a"
    evidence: dict[str, JsonValue] = Field(default_factory=dict)
    features: dict[str, FeatureValue] = Field(default_factory=dict)
    source: UnitSource
    provenance: Provenance
    status: UnitStatus = "candidate"
    rejection_reasons: list[str] = Field(default_factory=list)
    review: ReviewInfo = Field(default_factory=ReviewInfo)
