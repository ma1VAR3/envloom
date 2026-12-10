"""Task-level predictors used to evaluate the IRT model (``docs/06`` §6, ``docs/13`` E1/E2).

Every predictor implements :class:`TaskPredictor`; :class:`IrtPredictor` adapts
:class:`envloom.difficulty.irt.IrtModel`. Baselines:

* :class:`EmpiricalRateBaseline`: per-task empirical pass rate (and per-unit solve rate);
* :class:`BetaBaseline`: MoPPS-style per-task discounted ``Beta(1, 1)`` posterior mean;
* :class:`LogisticOnNBaseline`: logistic regression of the pass outcome on the unit count only.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from envloom.difficulty.fallback import BetaFallback
from envloom.difficulty.info import CompositionName, UnitInfo
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.outcomes import pass_outcome
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec

__all__ = [
    "BetaBaseline",
    "EmpiricalRateBaseline",
    "IrtPredictor",
    "LogisticOnNBaseline",
    "TaskPredictor",
    "UnitPredictor",
]


@runtime_checkable
class TaskPredictor(Protocol):
    """Anything that predicts task pass probabilities and learns from rollouts."""

    name: str

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Learn from rollouts (``infra_error`` rollouts must be ignored)."""
        ...

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """A new policy version was declared."""
        ...

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        """Probability that a rollout of ``spec`` fully succeeds."""
        ...

    def finalize(self) -> None:
        """Called once at the train/test split (e.g. to refit)."""
        ...


@runtime_checkable
class UnitPredictor(Protocol):
    """Optional: per-unit success predictions (unit-level metrics)."""

    def predict_unit_probs(self, spec: VariantSpec, policy_version: str) -> dict[str, float]:
        """Success probability of each unit of ``spec``."""
        ...


def _composition(info: UnitInfo | None, family: str) -> CompositionName:
    meta = info.family_meta(family) if info is not None else None
    return meta.composition if meta is not None else "all"


class IrtPredictor:
    """:class:`TaskPredictor` adapter of :class:`IrtModel` (refits at the split)."""

    def __init__(self, model: IrtModel, name: str = "irt") -> None:
        """Wrap ``model``."""
        self.model = model
        self.name = name

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Forward to :meth:`IrtModel.observe`."""
        self.model.observe(results, specs)

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """Forward to :meth:`IrtModel.advance`."""
        self.model.advance(policy_version, train_steps, parent)

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        """``Prediction.p_mean``."""
        return self.model.predict(spec, policy_version).p_mean

    def predict_unit_probs(self, spec: VariantSpec, policy_version: str) -> dict[str, float]:
        """Unit marginals from :meth:`IrtModel.predict_units`."""
        return {u.unit_id: u.q_mean for u in self.model.predict_units(spec, policy_version)}

    def finalize(self) -> None:
        """Refit before testing."""
        self.model.refit()


class EmpiricalRateBaseline:
    """Per-task empirical pass rate ``(s + 0.5) / (n + 1)``; unseen tasks get the global rate.

    Also predicts units by their empirical solve rate (unseen units: global unit rate).
    """

    name = "empirical"

    def __init__(self, unit_info: UnitInfo | None = None) -> None:
        """Create the baseline (``unit_info`` supplies composition rules)."""
        self._info = unit_info
        self._task: dict[str, list[float]] = {}
        self._unit: dict[str, list[float]] = {}

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Count outcomes."""
        for res in results:
            if not res.usable_for_learning:
                continue
            spec = specs[res.task_id]
            y = pass_outcome(res, spec, _composition(self._info, spec.family))
            if y is not None:
                acc = self._task.setdefault(spec.variant_id, [0.0, 0.0])
                acc[0] += y
                acc[1] += 1.0
            for ru in res.units:
                if ru.outcome != "error":
                    uacc = self._unit.setdefault(ru.unit_id, [0.0, 0.0])
                    uacc[0] += 1.0 if ru.outcome == "solved" else 0.0
                    uacc[1] += 1.0

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """Ignored (no staleness handling)."""

    @staticmethod
    def _rate(table: Mapping[str, list[float]], key: str) -> float:
        acc = table.get(key)
        if acc is not None:
            return (acc[0] + 0.5) / (acc[1] + 1.0)
        succ = sum(a[0] for a in table.values())
        total = sum(a[1] for a in table.values())
        return (succ + 0.5) / (total + 1.0)

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        """Empirical rate of the task."""
        return self._rate(self._task, spec.variant_id)

    def predict_unit_probs(self, spec: VariantSpec, policy_version: str) -> dict[str, float]:
        """Empirical solve rate of each unit."""
        return {u: self._rate(self._unit, u) for u in spec.unit_ids}

    def finalize(self) -> None:
        """Nothing to do."""


class BetaBaseline:
    """MoPPS-style per-task discounted Beta posterior mean (``docs/06`` §7 with ``Beta(1, 1)``)."""

    name = "beta"

    def __init__(self, discount: float = 0.9, unit_info: UnitInfo | None = None) -> None:
        """Create the baseline."""
        self._beta = BetaFallback(discount)
        self._info = unit_info
        self._ordinal: dict[str, int] = {}
        self._next = 0

    def _step(self, version: str) -> int:
        if version not in self._ordinal:
            self._ordinal[version] = self._next
        return self._ordinal[version]

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Update per-task posteriors."""
        for res in results:
            if not res.usable_for_learning:
                continue
            spec = specs[res.task_id]
            y = pass_outcome(res, spec, _composition(self._info, spec.family))
            if y is not None:
                self._beta.update(spec.variant_id, y, 1.0 - y, self._step(res.policy_version))

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """Move to the next discount step."""
        if policy_version not in self._ordinal:
            self._next += 1
            self._ordinal[policy_version] = self._next

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        """Posterior mean (0.5 for unseen tasks)."""
        state = self._beta.get(spec.variant_id, self._ordinal.get(policy_version, self._next))
        return 0.5 if state is None else state.mean

    def finalize(self) -> None:
        """Nothing to do."""


class LogisticOnNBaseline:
    """``logit P(pass) = a + b·n`` fitted by Newton's method on all observed rollouts."""

    name = "logistic_n"

    def __init__(self, unit_info: UnitInfo | None = None, ridge: float = 1e-3) -> None:
        """Create the baseline (``ridge`` regularizes the fit)."""
        self._info = unit_info
        self._ridge = ridge
        self._counts: dict[int, list[float]] = {}
        self._coef: tuple[float, float] | None = None

    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Accumulate (n, outcome) counts."""
        for res in results:
            if not res.usable_for_learning:
                continue
            spec = specs[res.task_id]
            y = pass_outcome(res, spec, _composition(self._info, spec.family))
            if y is not None:
                acc = self._counts.setdefault(len(spec.unit_ids), [0.0, 0.0])
                acc[0] += y
                acc[1] += 1.0
                self._coef = None

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """Ignored."""

    def _fit(self) -> tuple[float, float]:
        if self._coef is not None:
            return self._coef
        ns = sorted(self._counts)
        x = np.array([[1.0, float(n)] for n in ns]).reshape(-1, 2)
        succ = np.array([self._counts[n][0] for n in ns])
        tot = np.array([self._counts[n][1] for n in ns])
        beta = np.zeros(2)
        for _ in range(50):
            p = 1.0 / (1.0 + np.exp(-(x @ beta)))
            grad = x.T @ (succ - tot * p) - self._ridge * beta
            hess = -(x.T * (tot * p * (1.0 - p))) @ x - self._ridge * np.eye(2)
            step = np.linalg.solve(hess, -grad)
            beta = beta + step
            if float(np.abs(step).max()) < 1e-10:
                break
        self._coef = (float(beta[0]), float(beta[1]))
        return self._coef

    def predict_pass(self, spec: VariantSpec, policy_version: str) -> float:
        """Logistic prediction from the unit count."""
        a, b = self._fit()
        return 1.0 / (1.0 + math.exp(-(a + b * len(spec.unit_ids))))

    def finalize(self) -> None:
        """Fit now."""
        self._fit()
