"""Calibration metrics for the difficulty model (``docs/06`` §6).

All functions take predicted probabilities ``p`` and outcomes ``y`` in ``[0, 1]`` (fractional
outcomes are allowed; they are treated as soft labels) and optional non-negative weights.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from envloom.schemas._base import Record

__all__ = [
    "CalibrationSummary",
    "ReliabilityBin",
    "brier_score",
    "calibration_by_group",
    "expected_calibration_error",
    "log_loss",
    "reliability_bins",
    "summarize",
    "zero_variance_accuracy",
]

FloatArray = npt.NDArray[np.float64]
ArrayLike = Sequence[float] | FloatArray

_EPS = 1e-6


class ReliabilityBin(Record):
    """One bin of a reliability diagram."""

    lo: float
    hi: float
    count: float
    mean_predicted: float
    mean_observed: float


class CalibrationSummary(Record):
    """Log loss, Brier score and ECE of a set of predictions."""

    n: int
    log_loss: float
    brier: float
    ece: float
    mean_predicted: float
    mean_observed: float


def _arrays(
    p: ArrayLike, y: ArrayLike, weights: ArrayLike | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    pa = np.asarray(p, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    wa = np.ones_like(pa) if weights is None else np.asarray(weights, dtype=np.float64)
    if pa.shape != ya.shape or pa.shape != wa.shape or pa.ndim != 1:
        raise ValueError("p, y and weights must be 1-D arrays of the same length")
    return pa, ya, wa


def log_loss(p: ArrayLike, y: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Mean negative log-likelihood (natural log); ``p`` clipped to ``[1e-6, 1 - 1e-6]``."""
    pa, ya, wa = _arrays(p, y, weights)
    if wa.sum() <= 0:
        return float("nan")
    pc = np.clip(pa, _EPS, 1.0 - _EPS)
    nll = -(ya * np.log(pc) + (1.0 - ya) * np.log1p(-pc))
    return float(np.sum(wa * nll) / wa.sum())


def brier_score(p: ArrayLike, y: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Mean squared error between predicted probability and outcome."""
    pa, ya, wa = _arrays(p, y, weights)
    if wa.sum() <= 0:
        return float("nan")
    return float(np.sum(wa * (pa - ya) ** 2) / wa.sum())


def reliability_bins(
    p: ArrayLike, y: ArrayLike, n_bins: int = 10, weights: ArrayLike | None = None
) -> list[ReliabilityBin]:
    """Equal-width reliability diagram bins (empty bins omitted)."""
    pa, ya, wa = _arrays(p, y, weights)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(pa, edges[1:-1], right=False), 0, n_bins - 1)
    counts = np.bincount(idx, weights=wa, minlength=n_bins)
    sum_p = np.bincount(idx, weights=wa * pa, minlength=n_bins)
    sum_y = np.bincount(idx, weights=wa * ya, minlength=n_bins)
    bins = []
    for b in range(n_bins):
        if counts[b] > 0:
            bins.append(
                ReliabilityBin(
                    lo=float(edges[b]),
                    hi=float(edges[b + 1]),
                    count=float(counts[b]),
                    mean_predicted=float(sum_p[b] / counts[b]),
                    mean_observed=float(sum_y[b] / counts[b]),
                )
            )
    return bins


def expected_calibration_error(
    p: ArrayLike, y: ArrayLike, n_bins: int = 10, weights: ArrayLike | None = None
) -> float:
    """ECE: count-weighted mean ``|mean predicted - mean observed|`` over equal-width bins."""
    bins = reliability_bins(p, y, n_bins, weights)
    total = sum(b.count for b in bins)
    if total <= 0:
        return float("nan")
    return float(sum(b.count * abs(b.mean_predicted - b.mean_observed) for b in bins) / total)


def summarize(
    p: ArrayLike, y: ArrayLike, n_bins: int = 10, weights: ArrayLike | None = None
) -> CalibrationSummary:
    """All scalar metrics at once."""
    pa, ya, wa = _arrays(p, y, weights)
    total = float(wa.sum())
    return CalibrationSummary(
        n=len(pa),
        log_loss=log_loss(pa, ya, wa),
        brier=brier_score(pa, ya, wa),
        ece=expected_calibration_error(pa, ya, n_bins, wa),
        mean_predicted=float(np.sum(wa * pa) / total) if total > 0 else float("nan"),
        mean_observed=float(np.sum(wa * ya) / total) if total > 0 else float("nan"),
    )


def calibration_by_group(
    p: ArrayLike, y: ArrayLike, groups: Sequence[str], n_bins: int = 10
) -> dict[str, CalibrationSummary]:
    """:func:`summarize` per group label (e.g. repo, family, op class, n bucket), sorted."""
    pa, ya, _ = _arrays(p, y, None)
    if len(groups) != len(pa):
        raise ValueError("groups must have the same length as p")
    labels = np.asarray(groups, dtype=object)
    out: dict[str, CalibrationSummary] = {}
    for g in sorted(set(groups)):
        mask = labels == g
        out[g] = summarize(pa[mask], ya[mask], n_bins)
    return out


def zero_variance_accuracy(
    p: ArrayLike, outcomes: Sequence[Sequence[float]]
) -> Mapping[str, float]:
    """How well predictions anticipate zero-variance groups (all-pass or all-fail).

    For a group of ``G`` rollouts of one task with predicted pass probability ``p``, the
    predicted probability that the group has zero variance is ``p^G + (1 - p)^G``.

    Args:
        p: Predicted pass probability per group.
        outcomes: Binary outcomes of the rollouts of each group.

    Returns:
        ``{"n_groups", "observed_rate", "predicted_rate", "accuracy", "brier", "log_loss"}``;
        ``accuracy`` thresholds the predicted zero-variance probability at 0.5.
    """
    pa = np.asarray(p, dtype=np.float64)
    if len(outcomes) != len(pa):
        raise ValueError("one outcome list per prediction is required")
    if len(pa) == 0:
        nan = float("nan")
        keys = ("observed_rate", "predicted_rate", "accuracy", "brier", "log_loss")
        return {"n_groups": 0.0, **dict.fromkeys(keys, nan)}
    sizes = np.array([len(o) for o in outcomes], dtype=np.float64)
    observed = np.array(
        [1.0 if len(o) > 0 and (min(o) >= 1.0 or max(o) <= 0.0) else 0.0 for o in outcomes]
    )
    predicted = pa**sizes + (1.0 - pa) ** sizes
    return {
        "n_groups": float(len(pa)),
        "observed_rate": float(observed.mean()),
        "predicted_rate": float(predicted.mean()),
        "accuracy": float(np.mean((predicted >= 0.5) == (observed >= 0.5))),
        "brier": brier_score(predicted, observed),
        "log_loss": log_loss(predicted, observed),
    }
