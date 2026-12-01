"""The ``units.json`` verifier contract (``docs/04`` §3)."""

from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from envloom.schemas._base import InfraErrorKind, Record, RewardMode, VersionedRecord

__all__ = ["Regressions", "UnitOutcome", "VerifierOutput", "VerifierUnitResult"]

#: Outcome of one unit in one rollout. ``error`` means the verifier could not decide.
UnitOutcome = Literal["solved", "unsolved", "error"]


class VerifierUnitResult(Record):
    """Per-unit result written by a verifier."""

    unit_id: str
    outcome: UnitOutcome
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class Regressions(Record):
    """Failing tests not explained by any unsolved unit."""

    count: int = Field(default=0, ge=0)
    tests: list[str] = Field(default_factory=list)


class VerifierOutput(VersionedRecord):
    """Contents of ``/logs/verifier/units.json``.

    ``signals`` carries non-scoring observations such as tamper indicators (``docs/11`` §2).
    When ``infra_error`` is true the rollout is invalid and must be excluded from learning (D-18).
    """

    reward_mode: RewardMode
    reward: float
    units: list[VerifierUnitResult]
    regressions: Regressions = Field(default_factory=Regressions)
    infra_error: bool = False
    infra_error_kind: InfraErrorKind | None = None
    signals: dict[str, JsonValue] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_infra(self) -> Self:
        if self.infra_error_kind is not None and not self.infra_error:
            raise ValueError("infra_error_kind is set but infra_error is false")
        return self
