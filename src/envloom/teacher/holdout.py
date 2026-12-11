"""Holdout plan and overfitting detector (``docs/07`` §5, D-09, D-33).

**Holdout plan.** User-marked holdout repos are never proposed for training. With fewer than
``teacher.holdout.min_repos_for_repo_holdout`` active repos (training plus holdout), or when no
repo is marked holdout, the teacher additionally holds out **modules** of every training repo: a
module (``Unit.locus.file``) is held out when a hash of ``(seed, repo, module)`` falls below
:data:`HOLDOUT_FRACTION`; if that picks none, the module with the smallest hash is held out. Repos
with fewer than :data:`MIN_MODULES` modules hold out a hash-selected **unit subset** instead (units
without a locus always use the unit rule). Each decision depends only on the seed and the
module's or unit's own identity, so adding units or repos never moves another module across the
split (``docs/09``) [DEFAULT].

**Detector.** Eval-only probe results are compared with the difficulty model's predictions for
the version that produced them. A one-dimensional MAP fit of a logit offset ``delta`` (prior
``N(0, 1)``) over the probes of one round gives ``theta_holdout = theta_train + delta`` on the
model's scale, so ``gap = -delta``. This assumes the model never learns from eval-only probes
(held-out units keep their feature-prior difficulties, ``docs/07`` §5); the session must not pass
them to ``DifficultyModel.observe``. The slope of the gap over the last :data:`GAP_WINDOW`
estimates (per 1k trainer steps) drives the exploration multiplier: above
``gap_tolerance_per_1k`` it is multiplied by ``1 + explore_gain`` (at most
:data:`MAX_EXPLORE_STEPS` times), at or below half the tolerance it decays back by the same factor
towards 1 [DEFAULT].
"""

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import JsonValue

from envloom.config.models import HoldoutConfig
from envloom.schemas.events import ExplorationAdjustedPayload
from envloom.schemas.unit import Unit
from envloom.seeding import derive_seed

__all__ = [
    "GAP_WINDOW",
    "HOLDOUT_FRACTION",
    "MAX_EXPLORE_STEPS",
    "MIN_MODULES",
    "MIN_PROBE_OBSERVATIONS",
    "HoldoutPlan",
    "OverfitDetector",
    "fit_offset",
    "plan_holdout",
    "unit_module",
]

#: Share of modules (or units) held out within training repos in module mode [DEFAULT].
HOLDOUT_FRACTION = 0.2
#: Fewer modules than this in a repo: hold out a unit subset instead [DEFAULT].
MIN_MODULES = 3
#: Probe outcomes needed before a round yields a gap estimate [DEFAULT].
MIN_PROBE_OBSERVATIONS = 8
#: Gap estimates used for the slope [DEFAULT].
GAP_WINDOW = 4
#: Most consecutive increases of the exploration multiplier [DEFAULT].
MAX_EXPLORE_STEPS = 3
#: Prior standard deviation of the holdout offset ``delta`` (logits) [DEFAULT].
DELTA_PRIOR_SD = 1.0


def unit_module(unit: Unit) -> str | None:
    """The module of a unit (its locus file), or ``None`` without a locus."""
    return unit.locus.file if unit.locus is not None else None


def _fraction(seed: int, *scope: str) -> float:
    # Module paths contain '/', which scope components must not: hash them first.
    parts = [hashlib.sha256(s.encode()).hexdigest()[:16] for s in scope]
    return derive_seed(seed, "teacher", "holdout", *parts) / 2.0**64


@dataclass(frozen=True, slots=True)
class HoldoutPlan:
    """Which repos, modules and units are kept out of training."""

    mode: Literal["repo", "module"]
    holdout_repos: frozenset[str]
    held_out_units: frozenset[str] = frozenset()
    """Units of training repos that are held out (module mode)."""
    held_out_modules: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Held-out modules per training repo (module mode; diagnostics)."""

    def is_training_unit(self, unit_id: str, repo_id: str) -> bool:
        """Whether a unit may appear in a training proposal."""
        return repo_id not in self.holdout_repos and unit_id not in self.held_out_units

    def is_probe_unit(self, unit_id: str, repo_id: str) -> bool:
        """Whether a unit belongs to the held-out side (holdout repo or held-out module/unit)."""
        return repo_id in self.holdout_repos or unit_id in self.held_out_units


def plan_holdout(
    training: Sequence[str],
    holdout: Sequence[str],
    units_by_repo: Mapping[str, Iterable[Unit]],
    *,
    seed: int,
    min_repos: int,
) -> HoldoutPlan:
    """Decide the holdout split for the session's repos (see the module docstring)."""
    holdout_set = frozenset(holdout)
    if len(set(training) | holdout_set) >= min_repos and holdout_set:
        return HoldoutPlan(mode="repo", holdout_repos=holdout_set)
    held: set[str] = set()
    modules_out: dict[str, tuple[str, ...]] = {}
    for repo_id in sorted(set(training) - holdout_set):
        units = sorted(units_by_repo.get(repo_id, ()), key=lambda u: u.unit_id)
        modules = sorted({m for u in units if (m := unit_module(u)) is not None})
        chosen: set[str] = set()
        if len(modules) >= MIN_MODULES:
            fracs = {m: _fraction(seed, repo_id, m) for m in modules}
            chosen = {m for m in modules if fracs[m] < HOLDOUT_FRACTION}
            if not chosen:
                chosen = {min(modules, key=lambda m: (fracs[m], m))}
            modules_out[repo_id] = tuple(sorted(chosen))
        for unit in units:
            module = unit_module(unit)
            if len(modules) >= MIN_MODULES and module is not None:
                if module in chosen:
                    held.add(unit.unit_id)
            elif _fraction(seed, repo_id, "unit", unit.unit_id) < HOLDOUT_FRACTION:
                held.add(unit.unit_id)
    return HoldoutPlan(
        mode="module",
        holdout_repos=holdout_set,
        held_out_units=frozenset(held),
        held_out_modules=modules_out,
    )


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fit_offset(
    observations: Sequence[tuple[float, float]], prior_sd: float = DELTA_PRIOR_SD
) -> float:
    """MAP logit offset ``delta`` with ``y ~ Bernoulli(sigmoid(logit + delta))``, prior N(0, sd²).

    ``y`` may be fractional (fraction rewards). Newton's method, 25 steps at most.
    """
    delta = 0.0
    inv_var = 1.0 / prior_sd**2
    for _ in range(25):
        grad = -delta * inv_var
        hess = -inv_var
        for logit, y in observations:
            p = _sigmoid(logit + delta)
            grad += y - p
            hess -= p * (1.0 - p)
        step = grad / hess
        delta -= max(min(step, 1.0), -1.0)
        if abs(step) < 1e-10:
            break
    return delta


def _slope(points: Sequence[tuple[float, float]]) -> float | None:
    if len(points) < 2:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx


class OverfitDetector:
    """Gap between training and held-out ability, and the exploration multiplier it controls."""

    def __init__(self) -> None:
        """Start with no probes, no gap estimates and multiplier 1."""
        self.pending: list[tuple[float, float]] = []
        """``(predicted logit, outcome)`` of probes since the last estimate."""
        self.history: list[tuple[int, float]] = []
        """``(cumulative trainer steps, gap)`` per estimate, oldest first (last 32 kept)."""
        self.multiplier = 1.0

    def add(self, logit: float, outcome: float) -> None:
        """Record one probe outcome (in ``[0, 1]``) and its predicted logit."""
        self.pending.append((logit, min(max(outcome, 0.0), 1.0)))

    @property
    def gap(self) -> float | None:
        """Latest ``theta_train - theta_holdout`` estimate, if any."""
        return self.history[-1][1] if self.history else None

    def gap_rate(self) -> float | None:
        """Slope of the gap per 1k trainer steps over the last :data:`GAP_WINDOW` estimates."""
        slope = _slope([(s / 1000.0, g) for s, g in self.history[-GAP_WINDOW:]])
        return slope

    def estimate(
        self, steps: int, config: HoldoutConfig, new_repo_weight: float
    ) -> ExplorationAdjustedPayload | None:
        """Close a probe round: estimate the gap and adjust the multiplier.

        Returns the ``exploration_adjusted`` payload when the multiplier changed.
        """
        if len(self.pending) < MIN_PROBE_OBSERVATIONS:
            return None
        gap = -fit_offset(self.pending)
        self.pending = []
        if self.history and self.history[-1][0] == steps:
            self.history[-1] = (steps, gap)
        else:
            self.history.append((steps, gap))
        self.history = self.history[-32:]
        rate = self.gap_rate()
        if rate is None or config.explore_gain <= 0:
            return None
        factor = 1.0 + config.explore_gain
        old = self.multiplier
        if rate > config.gap_tolerance_per_1k:
            new = min(old * factor, factor**MAX_EXPLORE_STEPS)
            reason = f"holdout gap grows {rate:.3f} logits per 1k steps"
        elif rate <= 0.5 * config.gap_tolerance_per_1k:
            new = max(old / factor, 1.0)
            reason = f"holdout gap stable ({rate:.3f} logits per 1k steps)"
        else:
            return None
        if math.isclose(new, old, rel_tol=0.0, abs_tol=1e-12):
            return None
        self.multiplier = new
        return ExplorationAdjustedPayload(
            old_weights=self.weights(old, new_repo_weight),
            new_weights=self.weights(new, new_repo_weight),
            reason=reason,
        )

    @staticmethod
    def weights(multiplier: float, new_repo_weight: float) -> dict[str, float]:
        """Effective T2 weight and unit-novelty exponent for a multiplier."""
        return {"new_repo": new_repo_weight * multiplier, "unit_novelty_exponent": multiplier}

    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state."""
        return {
            "pending": [[a, b] for a, b in self.pending],
            "history": [[s, g] for s, g in self.history],
            "multiplier": self.multiplier,
        }

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore :meth:`state_dict` output."""
        pending = state["pending"]
        history = state["history"]
        multiplier = state["multiplier"]
        if not isinstance(pending, list) or not isinstance(history, list):
            raise ValueError("invalid overfit detector state")
        if not isinstance(multiplier, int | float):
            raise ValueError("invalid overfit detector multiplier")
        self.pending = [(_num(p, 0), _num(p, 1)) for p in pending]
        self.history = [(int(_num(h, 0)), _num(h, 1)) for h in history]
        self.multiplier = float(multiplier)


def _num(pair: JsonValue, i: int) -> float:
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("invalid overfit detector entry")
    value = pair[i]
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError("invalid overfit detector entry")
    return float(value)
