"""Scoring terms (docs/07 §3, §9)."""

import numpy as np
import pytest

from envloom.teacher.scoring import (
    COLD_BAND,
    band_weight,
    cold_start_weight,
    info_bonus,
    learning_value,
    posterior_variance,
    widen_band,
)


def test_learning_values() -> None:
    p = np.array([0.0, 0.5, 1.0, 0.1])
    mixed = learning_value(p, "mixed_group", 8)
    assert mixed == pytest.approx([0.0, 1 - 2 * 0.5**8, 0.0, 1 - 0.1**8 - 0.9**8])
    assert learning_value(p, "variance", 8) == pytest.approx([0.0, 1.0, 0.0, 0.36])
    frac = learning_value(p, "mixed_group", 8, reward_var=np.array([0.0, 0.05, 0.3, 0.1]))
    assert frac == pytest.approx([0.0, 0.2, 1.0, 0.4])
    hard = learning_value(
        np.array([0.05, 0.6]), "frontier_eval", 8, upper=np.array([0.08, 0.9]), band_high=0.75
    )
    assert hard[0] == pytest.approx(0.95) and hard[1] == 0.0


def test_band_weight_and_info_bonus() -> None:
    w = band_weight(np.array([0.5, 0.25, 0.15, 0.95]), (0.25, 0.75))
    assert w[0] == 1.0 and w[1] == 1.0
    assert w[2] == pytest.approx(np.exp(-1.0)) and w[3] < 0.05
    var = posterior_variance(np.array([0.2, 0.4]), np.array([0.8, 0.45]))
    assert var[0] > var[1] > 0
    bonus = info_bonus(np.array([0.5, 0.5, 0.95]), np.array([0.25, 0.01, 0.25]), (0.25, 0.75), 0.2)
    assert bonus == pytest.approx([0.2, 0.008, 0.0])


def test_cold_start_widening() -> None:
    assert cold_start_weight(None) == 0.0
    assert cold_start_weight(1.5) == 1.0 and cold_start_weight(0.1) == 0.0
    assert widen_band((0.25, 0.75), 1.0) == COLD_BAND
    assert widen_band((0.25, 0.75), 0.0) == (0.25, 0.75)
    lo, hi = widen_band((0.25, 0.75), 0.5)
    assert 0.1 < lo < 0.25 and 0.75 < hi < 0.9
