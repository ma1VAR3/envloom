"""Teacher interface (``docs/07-teacher-sampler.md``, D-08, D-09)."""

from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from envloom.difficulty.base import DifficultyModel
from envloom.schemas._base import Record
from envloom.schemas.events import CandidateRecord
from envloom.schemas.variant import VariantSpec

__all__ = ["Candidate", "CandidateKind", "Proposal", "ProposalRequest", "Teacher"]

#: Novelty tier of a candidate (``docs/07`` §4).
CandidateKind = Literal["reuse", "new_variant", "new_repo"]


class Candidate(Record):
    """A task the teacher could propose: an existing task or an unbuilt variant spec."""

    spec: VariantSpec
    kind: CandidateKind
    task_id: str | None = None
    """Set when the variant is already materialized (archive or prefetch buffer)."""


class ProposalRequest(Record):
    """A request for ``n`` tasks for the given policy version."""

    request_id: str
    n: int = Field(ge=1)
    policy_version: str
    include_eval_probes: bool = True


class Proposal(Record):
    """The teacher's answer: selected candidates plus the scored candidate set for the event log."""

    request_id: str
    selected: list[Candidate]
    scored: list[CandidateRecord]
    """Top-K scored candidates and a random sample of the rest (``docs/07`` §8)."""
    eval_probes: list[Candidate] = Field(default_factory=list)
    """Held-out probes to run without gradient (``docs/07`` §5)."""
    rng_path: str


@runtime_checkable
class Teacher(Protocol):
    """Chooses and creates tasks at the policy's learning frontier."""

    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """Select a batch. Must be a pure function of (state, request, model state, rng)."""
        ...
