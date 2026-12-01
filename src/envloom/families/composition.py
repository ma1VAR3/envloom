"""Built-in composition rules (``docs/04`` §4).

These give the *uncorrected* prediction from per-unit success probabilities. The difficulty model
adds learned corrections (load term, rollout effect; ``docs/06`` §2.2) on top.
"""

from collections.abc import Mapping, Sequence

from envloom.families.base import RewardDistribution

__all__ = ["AllUnitsRule", "FractionRule", "KOfNRule", "OpaqueRule", "poisson_binomial"]


def poisson_binomial(probs: Sequence[float]) -> list[float]:
    """Distribution of the number of successes among independent Bernoulli trials.

    Returns a list ``pmf`` with ``pmf[k] = P(k successes)``, computed by dynamic programming.
    """
    pmf = [1.0]
    for p in probs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of range: {p}")
        nxt = [0.0] * (len(pmf) + 1)
        for k, mass in enumerate(pmf):
            nxt[k] += mass * (1.0 - p)
            nxt[k + 1] += mass * p
        pmf = nxt
    return pmf


class AllUnitsRule:
    """Task succeeds iff every unit succeeds (bugfix binary, PR review, reconstruction)."""

    name = "all"

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """Independent-units product."""
        p = 1.0
        for q in unit_success:
            p *= q
        return RewardDistribution.bernoulli(p)


class KOfNRule:
    """Task succeeds iff at least ``k`` units succeed."""

    name = "k_of_n"

    def __init__(self, k: int) -> None:
        if k < 0:
            raise ValueError("k must be non-negative")
        self.k = k

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """Poisson-binomial tail."""
        pmf = poisson_binomial(unit_success)
        return RewardDistribution.bernoulli(min(1.0, sum(pmf[self.k :])))


class FractionRule:
    """Reward is the fraction of units that succeed (bugfix fraction, detect, test writing)."""

    name = "fraction"

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """Poisson-binomial over ``k / n``."""
        n = len(unit_success)
        if n == 0:
            return RewardDistribution(values=(1.0,), probs=(1.0,))
        pmf = poisson_binomial(unit_success)
        return RewardDistribution(values=tuple(k / n for k in range(n + 1)), probs=tuple(pmf))


class OpaqueRule:
    """A single opaque unit is the whole task (imported tasks)."""

    name = "opaque"

    def predict(
        self, unit_success: Sequence[float], knobs: Mapping[str, object]
    ) -> RewardDistribution:
        """The single unit's probability."""
        if len(unit_success) != 1:
            raise ValueError("opaque tasks have exactly one unit")
        return RewardDistribution.bernoulli(unit_success[0])
