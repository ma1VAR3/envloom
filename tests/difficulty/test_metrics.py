"""Calibration metrics (docs/06 §6)."""

import math

import pytest

from envloom.difficulty.metrics import (
    brier_score,
    calibration_by_group,
    expected_calibration_error,
    log_loss,
    reliability_bins,
    summarize,
    zero_variance_accuracy,
)


def test_scalar_metrics_known_values() -> None:
    p, y = [0.8, 0.2, 0.5], [1.0, 0.0, 1.0]
    assert log_loss(p, y) == pytest.approx(-(2 * math.log(0.8) + math.log(0.5)) / 3)
    assert brier_score(p, y) == pytest.approx((0.04 + 0.04 + 0.25) / 3)
    assert log_loss([1.0], [0.0]) < 20  # clipped, finite
    assert log_loss(p, y, weights=[1, 1, 0]) == pytest.approx(-math.log(0.8))


def test_ece_and_reliability_bins() -> None:
    p = [0.15] * 10 + [0.85] * 10
    y = [0.0] * 9 + [1.0] + [1.0] * 6 + [0.0] * 4
    bins = reliability_bins(p, y, n_bins=10)
    assert [(b.lo, b.count) for b in bins] == [(0.1, 10.0), (0.8, 10.0)]
    assert bins[0].mean_observed == pytest.approx(0.1)
    assert expected_calibration_error(p, y) == pytest.approx((0.05 + 0.25) / 2)
    assert expected_calibration_error([0.3] * 4, [0, 1, 0, 0]) == pytest.approx(0.05)
    assert expected_calibration_error([1.0], [1.0]) == 0.0  # p = 1 falls in the last bin


def test_summary_and_groups() -> None:
    s = summarize([0.5, 0.5], [0.0, 1.0])
    assert s.n == 2 and s.ece == 0.0 and s.mean_observed == 0.5
    groups = calibration_by_group([0.9, 0.9, 0.1], [1.0, 0.0, 0.0], ["a", "a", "b"])
    assert list(groups) == ["a", "b"]
    assert groups["a"].ece == pytest.approx(0.4)
    with pytest.raises(ValueError, match="same length"):
        summarize([0.1], [0.0, 1.0])


def test_zero_variance_accuracy() -> None:
    out = zero_variance_accuracy([0.99, 0.5], [[1.0] * 4, [1.0, 0.0, 1.0, 0.0]])
    assert out["n_groups"] == 2
    assert out["observed_rate"] == 0.5
    assert out["accuracy"] == 1.0
    assert out["predicted_rate"] == pytest.approx((0.99**4 + 0.01**4 + 2 * 0.5**4) / 2)
    assert math.isnan(zero_variance_accuracy([], [])["accuracy"])
