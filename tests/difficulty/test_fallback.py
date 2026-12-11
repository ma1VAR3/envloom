"""Per-task discounted Beta fallback and misfit guard (docs/06 §6-7)."""

import json

import numpy as np
import pytest

from envloom.difficulty.fallback import BetaFallback, MisfitGuard, beta_from_moments


def test_beta_counts_and_discount() -> None:
    fb = BetaFallback(discount=0.5)
    state = fb.update("t", successes=3, failures=1, step=0)
    assert (state.alpha, state.beta) == (4.0, 2.0)
    # two version steps later the old pseudo-counts are discounted by 0.5**2
    view = fb.get("t", step=2)
    assert view is not None and (view.alpha, view.beta) == (1.0, 0.5)
    assert fb.get("t") is state  # no step: undiscounted state
    state = fb.update("t", successes=1, failures=0, step=2)
    assert (state.alpha, state.beta, state.n_obs) == (2.0, 0.5, 2)


def test_beta_moment_matched_init() -> None:
    a, b = beta_from_moments(0.2, 0.01)
    assert a / (a + b) == pytest.approx(0.2)
    assert a * b / ((a + b) ** 2 * (a + b + 1)) == pytest.approx(0.01)
    # pseudo-counts are clipped
    a, b = beta_from_moments(0.5, 1e-9)
    assert a + b == pytest.approx(20.0)
    fb = BetaFallback()
    state = fb.update("t", 0, 0, 0, init=(0.3, 0.02), n_obs=0)
    assert state.mean == pytest.approx(0.3)


def test_beta_sample_and_state_round_trip() -> None:
    fb = BetaFallback(0.9)
    for i in range(5):
        fb.update(f"t{i}", i, 4 - i, i)
    draws = [fb.sample("t3", np.random.default_rng(s)) for s in range(500)]
    assert all(d is not None for d in draws)
    assert np.mean([d for d in draws if d is not None]) == pytest.approx(4 / 6, abs=0.03)
    assert fb.sample("missing", np.random.default_rng(0)) is None
    other = BetaFallback()
    other.load_state_dict(json.loads(json.dumps(fb.state_dict())))
    assert other.state_dict() == fb.state_dict()


def test_misfit_guard_flags_and_resets() -> None:
    guard = MisfitGuard(max_ece=0.1, window=50, min_count=20)
    guard.record("good", [(0.5, float(i % 2)) for i in range(40)])
    guard.record("bad", [(0.9, 0.0) for _ in range(19)])
    assert guard.flagged_groups == []  # below min_count
    guard.record("bad", [(0.9, 0.0)])
    assert guard.flagged_groups == ["bad"]
    assert guard.ece("bad") == pytest.approx(0.9)
    restored = MisfitGuard(max_ece=0.1, window=50, min_count=20)
    restored.load_state_dict(json.loads(json.dumps(guard.state_dict())))
    assert restored.flagged("bad") and not restored.flagged("good")
    # rolling window: good outcomes push the old misfit out
    guard.record("bad", [(0.95, 1.0) for _ in range(50)])
    assert not guard.flagged("bad")
    guard.reset()
    assert guard.ece("bad") == 0.0
