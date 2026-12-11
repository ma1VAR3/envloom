"""Candidate scoring terms (``docs/07`` §3, §4, §9).

``score(s) = L(s) * N(s) + I(s) - mu * C(s)`` with

* ``L`` the learning value under one shared posterior draw times a soft band weight of the
  posterior mean,
* ``N`` the novelty multiplier (tier weight x count decay x unit novelty),
* ``I`` the information bonus and ``C`` the cost.

All functions are pure and vectorized over candidates (numpy arrays).
"""

import math

import numpy as np

from envloom.difficulty._arrays import FloatArray

__all__ = [
    "BAND_DECAY",
    "COLD_BAND",
    "COLD_EXPLORE_FLOOR",
    "INFO_BAND_MARGIN",
    "SD_NARROW",
    "SD_WIDE",
    "band_weight",
    "cold_start_weight",
    "info_bonus",
    "learning_value",
    "posterior_variance",
    "widen_band",
]

#: Width (probability) of the Gaussian fall-off of the band weight outside the band [DEFAULT].
BAND_DECAY = 0.1
#: The information bonus applies within the band widened by this margin [DEFAULT].
INFO_BAND_MARGIN = 0.15
#: Band and explore floor at full cold start (``docs/07`` §9) [DEFAULT].
COLD_BAND = (0.1, 0.9)
COLD_EXPLORE_FLOOR = 0.5
#: Ability posterior sd at which the cold-start widening is fully on / fully off [DEFAULT].
SD_WIDE = 1.0
SD_NARROW = 0.2
#: ``z`` of the 5% and 95% quantiles (posterior variance from a 90% interval).
_Z90 = 1.6448536269514722


def learning_value(
    p: FloatArray,
    objective: str,
    group_size: int,
    *,
    reward_var: FloatArray | None = None,
    upper: FloatArray | None = None,
    band_high: float = 1.0,
) -> FloatArray:
    """Learning value of each candidate under the sampled pass probability ``p``.

    * ``mixed_group``: ``1 - p^G - (1-p)^G``, the probability that a group of ``G`` rollouts has
      a non-zero advantage.
    * ``variance`` and ``sft_harvest``: ``4 p (1 - p)`` (scaled to ``[0, 1]`` like
      ``mixed_group``) [DEFAULT].
    * ``frontier_eval``: hard-but-valid tasks: ``1 - p`` where the upper 90% bound of pass@G is
      at most ``band_high``, else 0 [DEFAULT].

    For fraction reward modes, pass ``reward_var`` (predicted reward variance): the value is then
    ``min(1, 4 var)`` for every objective but ``frontier_eval`` [DEFAULT].
    """
    p = np.clip(p, 0.0, 1.0)
    if objective == "frontier_eval":
        hi = p if upper is None else np.clip(upper, 0.0, 1.0)
        pass_at_g = 1.0 - (1.0 - hi) ** group_size
        return np.where(pass_at_g <= band_high, 1.0 - p, 0.0)
    if reward_var is not None:
        return np.minimum(1.0, 4.0 * np.maximum(reward_var, 0.0))
    if objective == "mixed_group":
        return np.asarray(1.0 - p**group_size - (1.0 - p) ** group_size, dtype=np.float64)
    return np.asarray(4.0 * p * (1.0 - p), dtype=np.float64)


def band_weight(p_mean: FloatArray, band: tuple[float, float]) -> FloatArray:
    """Soft band window: 1 inside the band, ``exp(-(d / BAND_DECAY)^2)`` at distance ``d``."""
    lo, hi = band
    d = np.maximum(np.maximum(lo - p_mean, p_mean - hi), 0.0)
    return np.asarray(np.exp(-((d / BAND_DECAY) ** 2)), dtype=np.float64)


def posterior_variance(lo: FloatArray, hi: FloatArray) -> FloatArray:
    """``Var[p]`` from a 90% interval, assuming a normal posterior."""
    return np.asarray(((hi - lo) / (2.0 * _Z90)) ** 2, dtype=np.float64)


def info_bonus(
    p_mean: FloatArray, var_p: FloatArray, band: tuple[float, float], kappa: float
) -> FloatArray:
    """``kappa * Var[p] / 0.25`` for candidates within the widened band, else 0.

    ``Var[p]`` is normalized by its maximum (0.25) so ``kappa`` reads as a share of the largest
    learning value [DEFAULT].
    """
    lo, hi = band[0] - INFO_BAND_MARGIN, band[1] + INFO_BAND_MARGIN
    inside = (p_mean >= lo) & (p_mean <= hi)
    return np.where(inside, kappa * var_p / 0.25, 0.0)


def cold_start_weight(theta_sd: float | None) -> float:
    """How far a proposal is from settled (1 = cold start, 0 = ability known) (``docs/07`` §9)."""
    if theta_sd is None or not math.isfinite(theta_sd):
        return 0.0
    return min(max((theta_sd - SD_NARROW) / (SD_WIDE - SD_NARROW), 0.0), 1.0)


def widen_band(band: tuple[float, float], weight: float) -> tuple[float, float]:
    """Interpolate the band towards :data:`COLD_BAND` by ``weight`` (never narrower)."""
    lo, hi = band
    cold_lo, cold_hi = min(COLD_BAND[0], lo), max(COLD_BAND[1], hi)
    return lo + weight * (cold_lo - lo), hi + weight * (cold_hi - hi)
