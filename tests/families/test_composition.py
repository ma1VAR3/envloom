"""Tests for built-in composition rules (docs/04 §4)."""

import math

import pytest
from pydantic import ValidationError

from envloom.families.base import RewardDistribution
from envloom.families.composition import (
    AllUnitsRule,
    FractionRule,
    KOfNRule,
    OpaqueRule,
    poisson_binomial,
)


def test_poisson_binomial_matches_binomial_for_equal_probs() -> None:
    pmf = poisson_binomial([0.5] * 4)
    assert pmf == pytest.approx([math.comb(4, k) / 16 for k in range(5)])
    assert poisson_binomial([]) == [1.0]
    with pytest.raises(ValueError):
        poisson_binomial([1.5])


def test_all_units_is_product_and_monotone_in_supersets() -> None:
    rule = AllUnitsRule()
    small = rule.predict([0.9, 0.8], {}).mean
    big = rule.predict([0.9, 0.8, 0.7], {}).mean
    assert small == pytest.approx(0.72)
    assert big < small


def test_k_of_n_and_fraction() -> None:
    probs = [0.5, 0.5]
    assert KOfNRule(1).predict(probs, {}).mean == pytest.approx(0.75)
    assert KOfNRule(0).predict(probs, {}).mean == pytest.approx(1.0)
    frac = FractionRule().predict([1.0, 0.0, 0.5], {})
    assert frac.mean == pytest.approx(0.5)
    assert FractionRule().predict([], {}).mean == 1.0


def test_opaque_requires_one_unit() -> None:
    assert OpaqueRule().predict([0.3], {}).mean == pytest.approx(0.3)
    with pytest.raises(ValueError):
        OpaqueRule().predict([0.3, 0.4], {})


def test_reward_distribution_validation() -> None:
    with pytest.raises(ValidationError):
        RewardDistribution(values=(0.0, 1.0), probs=(0.5, 0.6))
    with pytest.raises(ValidationError):
        RewardDistribution(values=(0.0,), probs=(0.5, 0.5))
