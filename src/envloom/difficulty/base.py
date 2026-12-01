"""Difficulty model interface (``docs/06-difficulty-model.md``, D-07).

The model predicts the reward distribution of a variant spec for a policy version, including specs
that were never built or run, and learns from rollout results.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol, Self, runtime_checkable

import numpy as np
from pydantic import Field, JsonValue, model_validator

from envloom.schemas._base import Probability, Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec

__all__ = ["DifficultyModel", "FitReport", "PosteriorSample", "Prediction"]


class Prediction(Record):
    """Predicted outcome of a variant spec for one policy version."""

    p_mean: Probability
    """Posterior mean probability that the task is passed (binary reward)."""
    p_ci90: tuple[Probability, Probability]
    reward_mean: float
    """Expected reward under the variant's default reward mode."""
    reward_var: float = Field(ge=0.0)
    n_obs: int = Field(ge=0)
    """Observations of this exact task (unit-level evidence is not counted here)."""
    source: str = "irt_v1"
    """Which model produced the prediction (e.g. ``irt_v1``, ``beta_fallback``, ``blend``)."""

    @model_validator(mode="after")
    def _check_interval(self) -> Self:
        lo, hi = self.p_ci90
        if not lo <= self.p_mean <= hi:
            raise ValueError("p_mean must lie inside p_ci90")
        return self


class FitReport(Record):
    """Summary of an online update or a full refit."""

    kind: str
    n_observations: int = Field(ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    duration_s: float = Field(default=0.0, ge=0.0)


@runtime_checkable
class PosteriorSample(Protocol):
    """One joint posterior draw, shared by all candidates in a proposal (Thompson sampling)."""

    def pass_probability(self, spec: VariantSpec, policy_version: str) -> float:
        """Pass probability of ``spec`` under this draw."""
        ...


@runtime_checkable
class DifficultyModel(Protocol):
    """Learns task difficulty and policy ability from rollouts (``docs/06``)."""

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Incorporate rollout results (online update).

        Args:
            results: Reported rollouts; those with ``infra_error`` are ignored (D-18).
            specs: Variant spec of every task referenced in ``results``, keyed by task ID.
        """
        ...

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """Declare a new policy version reached after ``train_steps`` from ``parent``."""
        ...

    def refit(self) -> FitReport:
        """Run a full refit of all parameters (``docs/06`` §3)."""
        ...

    def predict(self, spec: VariantSpec, policy_version: str | None = None) -> Prediction:
        """Posterior predictive for ``spec`` (current policy version if ``None``)."""
        ...

    def sample(self, rng: np.random.Generator) -> PosteriorSample:
        """Draw one joint posterior sample for Thompson sampling."""
        ...

    def state_dict(self) -> dict[str, JsonValue]:
        """Serializable state for snapshots; must round-trip through :meth:`load_state_dict`."""
        ...

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore state produced by :meth:`state_dict`."""
        ...
