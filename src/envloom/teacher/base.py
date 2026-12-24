"""Teacher interface (``docs/07-teacher-sampler.md``, D-08, D-09)."""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field, JsonValue

from envloom.config.models import TeacherConfig
from envloom.difficulty.base import DifficultyModel
from envloom.families.base import Family
from envloom.schemas._base import Record
from envloom.schemas.events import CandidateRecord, ExplorationAdjustedPayload
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec

__all__ = [
    "Candidate",
    "CandidateKind",
    "Proposal",
    "ProposalRequest",
    "Teacher",
    "TeacherContext",
    "TeacherFactory",
    "TeacherHooks",
]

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
class TeacherContext(Protocol):
    """Read-only view of the workspace and session that a teacher proposes from (``docs/07`` §6).

    The session builds it; the teacher never touches storage, the catalog or sandboxes itself. All
    sequences are returned in a deterministic (sorted) order.
    """

    def training_repos(self) -> Sequence[str]:
        """Accepted repos of the session that are not user-marked holdout repos."""
        ...

    def holdout_repos(self) -> Sequence[str]:
        """Accepted repos the user marked as holdout (never proposed for training)."""
        ...

    def families(self, repo_id: str) -> Sequence[str]:
        """Families enabled for the session (``families_mix`` or goal) and eligible for the repo."""
        ...

    def family(self, name: str) -> Family:
        """The family plugin (constraints, knobs, neighbors, unit features)."""
        ...

    def family_mix(self) -> Mapping[str, float]:
        """Target family shares, resolved from ``teacher.families_mix`` or the goal; sums to 1."""
        ...

    def units(self, repo_id: str, family: str) -> Sequence[Unit]:
        """Validated units of the repo's current asset version for the family."""
        ...

    def archive(self) -> Sequence[Candidate]:
        """Materialized, gate-passing tasks (``kind="reuse"``, ``task_id`` set)."""
        ...

    def ready(self) -> Sequence[Candidate]:
        """Prefetched, validated variants not yet proposed (``task_id`` set)."""
        ...


@runtime_checkable
class Teacher(Protocol):
    """Chooses and creates tasks at the policy's learning frontier (``docs/07``).

    Lifecycle: the session calls :meth:`propose` per ``next_batch``, :meth:`substituted` for each
    selected task it had to replace, :meth:`observe` per ``report``, :meth:`advance` per
    ``advance``, :meth:`drain_adjustments` after each of those, :meth:`prefetch_targets` from its
    prefetch workers and :meth:`diagnostics` for ``status()``. Exposure/coverage statistics and the
    overfitting detector live in the teacher's state, which :meth:`state_dict` snapshots
    (``docs/09``). Every method that changes state is driven by a logged session event, so replay
    reproduces it. :class:`TeacherHooks` gives trivial defaults for the optional hooks.
    """

    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """Select a batch and record it in the teacher's exposure state.

        Must be a pure function of (teacher state, context contents, request, model state, rng),
        so replaying the event log reproduces every decision.
        """
        ...

    def prefetch_targets(
        self, n: int, model: DifficultyModel, rng: np.random.Generator
    ) -> list[VariantSpec]:
        """Unbuilt specs worth materializing ahead of time (``docs/07`` §7).

        Aimed at the frontier ``prefetch.lookahead_steps`` ahead. Must not change exposure state.
        """
        ...

    def observe(self, results: Sequence[RolloutResult], model: DifficultyModel) -> None:
        """Update coverage and the overfitting detector after a report (model already updated)."""
        ...

    def advance(self, policy_version: str, train_steps: int, model: DifficultyModel) -> None:
        """React to a new policy version (holdout cadence, exploration adjustment)."""
        ...

    def substituted(self, selected: VariantSpec, delivered: VariantSpec) -> None:
        """The session delivered ``delivered`` in place of the selected, unbuilt ``selected``.

        Called while applying the ``batch_delivered`` event (live and on replay), so exposure
        state can reflect what the trainer actually received.
        """
        ...

    def update_settings(self, config: TeacherConfig) -> None:
        """Apply new teacher settings mid-session (E-10); the session logs the change."""
        ...

    def drain_adjustments(self) -> list[ExplorationAdjustedPayload]:
        """Exploration adjustments made since the last call (logged as ``exploration_adjusted``).

        Derived from teacher state: replay drains them at the same points and discards them.
        """
        ...

    def diagnostics(self) -> dict[str, JsonValue]:
        """JSON diagnostics for ``session.status().teacher`` (e.g. train/holdout ability, gap)."""
        ...

    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state; round-trips through :meth:`load_state_dict`."""
        ...

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore state produced by :meth:`state_dict`."""
        ...


class TeacherHooks:
    """Trivial defaults for the optional parts of :class:`Teacher`; mix into simple teachers.

    No substitution bookkeeping, no exploration adjustments and empty diagnostics.
    """

    def substituted(self, selected: VariantSpec, delivered: VariantSpec) -> None:
        """Ignore substitutions."""
        return None

    def drain_adjustments(self) -> list[ExplorationAdjustedPayload]:
        """No adjustments."""
        return []

    def diagnostics(self) -> dict[str, JsonValue]:
        """No diagnostics."""
        return {}


#: Builds a session's teacher from its context, initial settings and teacher seed (derived from
#: the session seed). :func:`envloom.teacher.make_teacher` is the default.
TeacherFactory = Callable[[TeacherContext, TeacherConfig, int], Teacher]
