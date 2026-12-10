"""Per-task discounted Beta fallback and the misfit guard (``docs/06`` §6-7).

The Beta fallback is a MoPPS-style per-task posterior ``Beta(alpha, beta)`` whose pseudo-counts
are discounted by ``discount ** Delta`` where ``Delta`` is the number of policy-version steps
since the task was last updated. It serves opaque/imported tasks and is blended into IRT
predictions for groups whose rolling calibration error exceeds ``difficulty.max_ece``.
"""

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from pydantic import JsonValue

from envloom.difficulty._state import (
    StateError,
    decode_array,
    encode_array,
    get_dict,
    get_float,
    get_list,
)
from envloom.difficulty.metrics import expected_calibration_error

__all__ = ["BetaFallback", "BetaState", "MisfitGuard", "beta_from_moments"]

#: Pseudo-count bounds for moment-matched initialization [DEFAULT]: at least a uniform prior's
#: weight, at most the weight of a few groups, so observed outcomes dominate quickly.
_MIN_PSEUDO = 2.0
_MAX_PSEUDO = 20.0


@dataclass(slots=True)
class BetaState:
    """Posterior of one task."""

    alpha: float
    beta: float
    step: int
    """Policy-version ordinal of the last update (for discounting)."""
    n_obs: int = 0

    @property
    def mean(self) -> float:
        """Posterior mean."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        """Posterior variance."""
        s = self.alpha + self.beta
        return self.alpha * self.beta / (s * s * (s + 1.0))


def beta_from_moments(mean: float, var: float) -> tuple[float, float]:
    """Moment-match ``Beta(alpha, beta)`` to a mean and variance (clipped pseudo-count)."""
    m = min(max(mean, 1e-4), 1.0 - 1e-4)
    total = m * (1.0 - m) / var - 1.0 if var > 0 else _MAX_PSEUDO
    total = min(max(total, _MIN_PSEUDO), _MAX_PSEUDO)
    return m * total, (1.0 - m) * total


class BetaFallback:
    """Per-task discounted Beta posteriors (``docs/06`` §7)."""

    def __init__(self, discount: float = 0.9) -> None:
        """Create an empty fallback.

        Args:
            discount: Pseudo-count discount per policy-version step (``lambda``), in ``[0, 1]``.
        """
        self.discount = discount
        self._states: dict[str, BetaState] = {}

    def __contains__(self, key: str) -> bool:
        """Whether ``key`` has a posterior."""
        return key in self._states

    def update(
        self,
        key: str,
        successes: float,
        failures: float,
        step: int,
        init: tuple[float, float] | None = None,
        n_obs: int = 1,
    ) -> BetaState:
        """Add outcomes for ``key`` observed at version ordinal ``step``.

        Args:
            key: Task key (the variant ID).
            successes: Sum of (possibly fractional) successes.
            failures: Sum of failures.
            step: Policy-version ordinal of the observations.
            init: Initial ``(mean, var)`` used to moment-match the prior when the task is new
                (e.g. the IRT prediction); ``None`` means ``Beta(1, 1)``.
            n_obs: Number of rollouts in this update.
        """
        state = self._states.get(key)
        if state is None:
            a, b = beta_from_moments(*init) if init is not None else (1.0, 1.0)
            state = BetaState(alpha=a, beta=b, step=step)
            self._states[key] = state
        if step > state.step:
            factor = self.discount ** (step - state.step)
            state.alpha *= factor
            state.beta *= factor
            state.step = step
        state.alpha += successes
        state.beta += failures
        state.n_obs += n_obs
        return state

    def get(self, key: str, step: int | None = None) -> BetaState | None:
        """Return the (discounted to ``step``, if given) posterior of ``key``."""
        state = self._states.get(key)
        if state is None or step is None or step <= state.step:
            return state
        factor = self.discount ** (step - state.step)
        return BetaState(state.alpha * factor, state.beta * factor, step, state.n_obs)

    def sample(self, key: str, rng: np.random.Generator, step: int | None = None) -> float | None:
        """Thompson draw from the posterior of ``key`` (``None`` if unknown)."""
        state = self.get(key, step)
        if state is None:
            return None
        return float(rng.beta(max(state.alpha, 1e-6), max(state.beta, 1e-6)))

    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state; floats round-trip exactly."""
        keys = sorted(self._states)
        states = [self._states[k] for k in keys]
        return {
            "discount": self.discount,
            "keys": list(keys),
            "alpha": encode_array(np.array([s.alpha for s in states], dtype=np.float64)),
            "beta": encode_array(np.array([s.beta for s in states], dtype=np.float64)),
            "step": [s.step for s in states],
            "n_obs": [s.n_obs for s in states],
        }

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore :meth:`state_dict` output."""
        keys = [str(k) for k in get_list(state, "keys")]
        steps = [int(str(v)) for v in get_list(state, "step")]
        counts = [int(str(v)) for v in get_list(state, "n_obs")]
        alphas = decode_array(state["alpha"]).astype(np.float64)
        betas = decode_array(state["beta"]).astype(np.float64)
        if not len(keys) == len(steps) == len(counts) == len(alphas) == len(betas):
            raise StateError("Beta fallback state arrays have different lengths")
        self.discount = get_float(state, "discount")
        self._states = {
            key: BetaState(float(alphas[i]), float(betas[i]), steps[i], counts[i])
            for i, key in enumerate(keys)
        }


class MisfitGuard:
    """Rolling task-level calibration per group (``docs/06`` §6 guard).

    Records (prediction made *before* the outcome was seen, outcome) pairs per group in a window;
    a group is flagged when it has at least ``min_count`` pairs and their ECE exceeds ``max_ece``.
    """

    def __init__(
        self, max_ece: float, window: int = 512, min_count: int = 100, n_bins: int = 10
    ) -> None:
        """Create the guard.

        Args:
            max_ece: ECE threshold (``difficulty.max_ece``).
            window: Pairs kept per group [DEFAULT 512].
            min_count: Pairs needed before a group can be flagged [DEFAULT 100].
            n_bins: Equal-width bins of the ECE.
        """
        self.max_ece = max_ece
        self.window = window
        self.min_count = min_count
        self.n_bins = n_bins
        self._pairs: dict[str, deque[tuple[float, float]]] = {}
        self._flagged: set[str] = set()

    def record(self, group: str, pairs: Iterable[tuple[float, float]]) -> None:
        """Add ``(predicted, observed)`` pairs to ``group`` and re-evaluate its flag."""
        buf = self._pairs.setdefault(group, deque(maxlen=self.window))
        buf.extend(pairs)
        self._flagged.discard(group)
        if len(buf) >= self.min_count and self.ece(group) > self.max_ece:
            self._flagged.add(group)

    def ece(self, group: str) -> float:
        """Current rolling ECE of ``group`` (0 when empty)."""
        buf = self._pairs.get(group)
        if not buf:
            return 0.0
        arr = np.array(buf, dtype=np.float64)
        return expected_calibration_error(arr[:, 0], arr[:, 1], self.n_bins)

    def flagged(self, group: str) -> bool:
        """Whether ``group`` is currently miscalibrated."""
        return group in self._flagged

    @property
    def flagged_groups(self) -> list[str]:
        """Sorted flagged groups."""
        return sorted(self._flagged)

    def reset(self) -> None:
        """Forget all pairs and flags (after a refit, calibration must be re-established)."""
        self._pairs.clear()
        self._flagged.clear()

    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state."""
        pairs: dict[str, JsonValue] = {
            g: [[p, y] for p, y in self._pairs[g]] for g in sorted(self._pairs)
        }
        flagged: list[JsonValue] = [str(g) for g in sorted(self._flagged)]
        return {"pairs": pairs, "flagged": flagged}

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore :meth:`state_dict` output."""
        self._pairs = {}
        for group, items in get_dict(state, "pairs").items():
            if not isinstance(items, list):
                raise StateError("misfit guard pairs must be lists")
            buf: deque[tuple[float, float]] = deque(maxlen=self.window)
            for item in items:
                if not isinstance(item, list) or len(item) != 2:
                    raise StateError("misfit guard pair must be [predicted, observed]")
                buf.append((float(str(item[0])), float(str(item[1]))))
            self._pairs[group] = buf
        self._flagged = {str(g) for g in get_list(state, "flagged")}
