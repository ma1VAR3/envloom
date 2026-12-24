"""The task family plugin contract (``docs/04-family-interface.md``, D-06).

A task is a set of units from a repo's asset pool plus knob values, materialized into a Harbor task
whose verifier reports an outcome per unit. The core (difficulty model, teacher, sessions, export)
only uses the types defined here and never imports a concrete family.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field, JsonValue, model_validator

from envloom.llm.base import LLMClient
from envloom.runner.base import Runner
from envloom.sandbox.base import ImageRef, SandboxBackend
from envloom.schemas._base import Knobs, Probability, Record, RewardMode
from envloom.schemas.assets import ArtifactName
from envloom.schemas.repo import RepoProfile
from envloom.schemas.task import GateResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.schemas.verifier import VerifierOutput

__all__ = [
    "KNOB_DRIVEN_KINDS",
    "AssetPoolSummary",
    "BuildContext",
    "CompositionRule",
    "Family",
    "GateContext",
    "KnobDirection",
    "MaterializeContext",
    "MaterializeResult",
    "Neighbor",
    "RewardDistribution",
    "VariantConstraints",
    "uses_common_gates",
]

#: Unit kinds that a knob adds to a variant (bugfix ``decoys``, ``docs/05``). They are never primary
#: units: the teacher's search, ``Workspace.sample_specs`` and session contexts all skip them.
KNOB_DRIVEN_KINDS = frozenset({"decoy"})

#: Whether increasing a knob makes tasks harder (``docs/04`` §5).
KnobDirection = Literal["harder_up", "harder_down", "unknown"]


class RewardDistribution(Record):
    """A discrete reward distribution predicted for a variant."""

    values: tuple[float, ...]
    probs: tuple[Probability, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.values) != len(self.probs) or not self.values:
            raise ValueError("values and probs must be non-empty and the same length")
        if not math.isclose(sum(self.probs), 1.0, abs_tol=1e-6):
            raise ValueError("probs must sum to 1")
        return self

    @property
    def mean(self) -> float:
        """Expected reward."""
        return sum(v * p for v, p in zip(self.values, self.probs, strict=True))

    @classmethod
    def bernoulli(cls, p: float) -> Self:
        """A binary reward that is 1 with probability ``p``."""
        return cls(values=(0.0, 1.0), probs=(1.0 - p, p))


class VariantConstraints(Record):
    """Constraints every variant of a family must satisfy (``docs/04`` §6).

    Exclusivity is expressed per unit (``Unit.exclusivity_keys``): no two units in a variant may
    share a key.
    """

    min_units: int = Field(default=1, ge=0)
    max_units: int = Field(default=60, ge=1)
    max_hidden_fraction: Probability = 1.0
    require_visible: int = Field(default=0, ge=0)


class AssetPoolSummary(Record):
    """Summary returned by :meth:`Family.build_assets`."""

    repo_id: str
    family: str
    family_version: str
    units_validated: int = Field(ge=0)
    units_rejected: int = Field(ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    report_path: str | None = None


class MaterializeResult(Record):
    """Outcome of materializing one variant spec.

    ``spec`` may differ from the requested spec if the family dropped units (e.g. masked bugs) and
    re-derived the variant ID (``docs/05`` §2).
    """

    spec: VariantSpec
    task_dir: Path
    reward_modes: list[RewardMode]
    notes: list[str] = Field(default_factory=list)


class Neighbor(Record):
    """An adjacent variant in the variant graph, labelled by the move that reaches it."""

    move: str
    spec: VariantSpec


class _ContextBase(Protocol):
    """Services shared by every context.

    Contexts never expose host paths of the workspace itself: files come from
    :class:`~envloom.storage.Storage` as local read-only copies (``docs/17`` §2.1).
    """

    @property
    def logger(self) -> logging.Logger:
        """Logger to use for progress and diagnostics."""
        ...

    @property
    def family_config(self) -> Mapping[str, JsonValue]:
        """Raw ``families.<name>`` settings; validate with ``Family.config_model()``."""
        ...

    @property
    def scratch_dir(self) -> Path:
        """A private, empty local directory for this call; deleted afterwards."""
        ...

    @property
    def sandbox(self) -> SandboxBackend:
        """Backend for running repository code in containers."""
        ...

    def rng(self, *scope: str) -> np.random.Generator:
        """Derived-seed generator for this scope (``envloom.seeding``)."""
        ...

    def repo(self, repo_id: str) -> RepoProfile:
        """The onboarding profile of a repository."""
        ...

    def repo_dir(self, repo_id: str) -> Path:
        """Local read-only checkout of the onboarded (renamed) fork. Copy before modifying."""
        ...

    def repo_image(self, repo_id: str) -> ImageRef:
        """The repo base image: env image + clean renamed fork at ``/app`` with visible tests only.

        Task images are ``FROM`` it plus an overlay; verifiers start from it too. Built (or reused)
        with :func:`envloom.onboarding.ensure_repo_image` (``docs/03`` §2 step 3).
        """
        ...

    def repo_asset(self, repo_id: str, name: ArtifactName) -> Path:
        """Local read-only copy of an onboarding artifact (``envloom.schemas.assets``)."""
        ...


@runtime_checkable
class BuildContext(_ContextBase, Protocol):
    """Services available while building asset pools."""

    @property
    def llm(self) -> LLMClient | None:
        """LLM client, or ``None`` when all LLM roles are disabled for this family."""
        ...

    def existing_units(self, repo_id: str) -> list[Unit]:
        """Units of this family already stored for ``repo_id`` (idempotent, resumable builds)."""
        ...

    def save_units(self, units: Sequence[Unit]) -> None:
        """Persist units (validated or rejected) to the catalog; may be called incrementally."""
        ...


@runtime_checkable
class MaterializeContext(_ContextBase, Protocol):
    """Services available while materializing a variant (CPU only, deterministic, no LLM; D-23)."""

    def units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Load validated units by ID."""
        ...


@runtime_checkable
class GateContext(_ContextBase, Protocol):
    """Services available to validation gates."""

    @property
    def runner(self) -> Runner | None:
        """Runner for agent rollouts (Harbor), if configured.

        Gates that only run the verifier on the oracle or nop solution use :attr:`sandbox`.
        """
        ...

    def units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Load validated units by ID."""
        ...


@runtime_checkable
class CompositionRule(Protocol):
    """Maps per-unit success probabilities to a task reward distribution (``docs/04`` §4)."""

    name: str

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """Predict the reward distribution before the difficulty model's learned corrections."""
        ...


@runtime_checkable
class Gate(Protocol):
    """A deterministic validation check run on a materialized task (``docs/11`` §1)."""

    name: str

    def check(self, task_dir: Path, ctx: GateContext) -> GateResult:
        """Run the gate and return its result; must not raise for an ordinary failure."""
        ...


@runtime_checkable
class Family(Protocol):
    """A task family plugin (``docs/04`` §2).

    Implementations are registered with :func:`envloom.families.registry.register_family` or exposed
    through the ``envloom.families`` entry-point group.

    Optional attribute ``common_gates: bool`` (default ``True``, not part of the structural
    protocol): a family whose tasks have no repository image or verifier to run (e.g. the
    simulation-only ``synthetic`` family) sets it to ``False``. Materialization then runs only the
    family's own gates and a determinism check that rematerializes without running a verifier
    (see :func:`uses_common_gates`).
    """

    name: str
    """Unique lowercase family name, e.g. ``"bugfix"``."""
    version: str
    """Bumped whenever materialization or verifier semantics change; part of variant IDs."""

    # --- configuration ---
    def config_model(self) -> type[BaseModel]:
        """Pydantic model validating ``families.<name>`` in the configuration."""
        ...

    # --- assets (offline, model-independent) ---
    def eligible(self, repo: RepoProfile) -> tuple[bool, str]:
        """Whether this family can build units for ``repo`` and why not (``docs/17`` §4)."""
        ...

    def build_assets(self, repo: RepoProfile, ctx: BuildContext) -> AssetPoolSummary:
        """Build validated units for ``repo``; idempotent and resumable."""
        ...

    # --- variant space ---
    def knob_schema(self) -> type[BaseModel]:
        """Pydantic model of this family's knobs with ranges and defaults."""
        ...

    def knob_directions(self) -> Mapping[str, KnobDirection]:
        """Difficulty direction of each knob."""
        ...

    def constraints(self) -> VariantConstraints:
        """Constraints on unit sets."""
        ...

    def composition(self, reward_mode: RewardMode) -> CompositionRule:
        """Composition rule for a reward mode."""
        ...

    def unit_features(self, unit: Unit) -> Mapping[str, float | int | str | bool]:
        """Features of a unit used by the difficulty prior (``docs/06`` §5)."""
        ...

    # --- materialization (on demand, deterministic) ---
    def materialize(
        self, spec: VariantSpec, out_dir: Path, ctx: MaterializeContext
    ) -> MaterializeResult:
        """Write a Harbor task directory for ``spec`` into ``out_dir``; deterministic."""
        ...

    def gates(self) -> Sequence[Gate]:
        """Family-specific gates, run in addition to the common gates."""
        ...

    # --- outcomes ---
    def reward_modes(self) -> Sequence[RewardMode]:
        """Supported reward modes (first is the default)."""
        ...

    def parse_results(self, verifier_output_dir: Path) -> VerifierOutput:
        """Read ``units.json`` written by this family's verifier."""
        ...

    # --- optional helpers ---
    def neighbors(self, spec: VariantSpec) -> Sequence[Neighbor]:
        """Adjacent variants for the variant graph (may return an empty sequence)."""
        ...

    def describe(self, spec: VariantSpec, knobs: Knobs | None = None) -> str:
        """Human-readable description of a variant for reports."""
        ...


def uses_common_gates(family: object) -> bool:
    """Whether materialization runs the common gates for ``family`` (``docs/11`` §1).

    Reads the optional ``common_gates`` attribute (default ``True``), so families written before
    the attribute existed keep the full gate set.
    """
    return bool(getattr(family, "common_gates", True))
