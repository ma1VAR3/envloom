"""Shared base classes and type aliases for persisted schemas."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "KnobValue",
    "Knobs",
    "Probability",
    "Record",
    "VersionedRecord",
]

#: A probability in [0, 1].
Probability = Annotated[float, Field(ge=0.0, le=1.0)]

#: A single knob value. Families declare the allowed knobs and ranges in their knob schema.
KnobValue = int | float | str | bool

#: Knob settings of a variant.
Knobs = dict[str, KnobValue]

#: Family-independent reward modes; families may add custom ones.
RewardMode = Literal["binary", "fraction", "vector"] | str


class Record(BaseModel):
    """Base for all envloom data models: immutable, and unknown fields are rejected.

    Rejecting unknown fields catches typos in configs and version skew in persisted files early. Use
    ``model_copy(update=...)`` to derive a changed copy.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class VersionedRecord(Record):
    """A record persisted to disk or sent over an API; carries ``schema_version``."""

    schema_version: int = Field(default=1, ge=1)
