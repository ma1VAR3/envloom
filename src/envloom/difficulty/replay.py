"""Replay harness: time-split evaluation of difficulty predictors (``docs/06`` §6, ``docs/13``).

A replay feeds a time-ordered stream of :class:`ObserveEvent` and :class:`AdvanceEvent` into
several :class:`~envloom.difficulty.baselines.TaskPredictor`s. Events before ``split`` are training
data; each predictor's ``finalize`` (the IRT refit) runs at the split. Events after it are test
data: advances are still applied (they carry no outcomes), and every test rollout is predicted
from the training state. With ``prequential=True`` test batches are observed *after* being
predicted, so later test predictions also use earlier test outcomes (online evaluation).
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import Field

from envloom.difficulty.baselines import TaskPredictor, UnitPredictor
from envloom.difficulty.info import UnitInfo
from envloom.difficulty.metrics import (
    CalibrationSummary,
    ReliabilityBin,
    calibration_by_group,
    reliability_bins,
    summarize,
    zero_variance_accuracy,
)
from envloom.difficulty.outcomes import pass_outcome
from envloom.schemas._base import Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec

__all__ = [
    "AdvanceEvent",
    "ObserveEvent",
    "PredictorReport",
    "ReplayEvent",
    "ReplayReport",
    "n_bucket",
    "run_replay",
]


@dataclass(frozen=True, slots=True)
class ObserveEvent:
    """A reported batch of rollouts with the specs of their tasks (keyed by task ID)."""

    results: Sequence[RolloutResult]
    specs: Mapping[str, VariantSpec]


@dataclass(frozen=True, slots=True)
class AdvanceEvent:
    """A new policy version."""

    policy_version: str
    train_steps: int
    parent: str | None = None


ReplayEvent = ObserveEvent | AdvanceEvent


class PredictorReport(Record):
    """Held-out metrics of one predictor."""

    task: CalibrationSummary
    unit: CalibrationSummary | None = None
    reliability: list[ReliabilityBin] = Field(default_factory=list)
    zero_variance: dict[str, float] = Field(default_factory=dict)
    by_group: dict[str, CalibrationSummary] = Field(default_factory=dict)
    """Task-level calibration by ``repo:<id>``, ``family:<name>`` and ``n:<bucket>``."""
    train_seconds: float = 0.0
    test_seconds: float = 0.0


class ReplayReport(Record):
    """Result of :func:`run_replay`."""

    split: int
    prequential: bool
    n_train_rollouts: int
    n_test_rollouts: int
    predictors: dict[str, PredictorReport]


def n_bucket(n: int) -> str:
    """Unit-count bucket label used for by-group calibration."""
    if n <= 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 7:
        return "4-7"
    return "8+"


@dataclass(slots=True)
class _Collected:
    p: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    groups: list[list[str]] = field(default_factory=list)
    unit_p: list[float] = field(default_factory=list)
    unit_y: list[float] = field(default_factory=list)
    zv: dict[tuple[str, ...], tuple[float, list[float]]] = field(default_factory=dict)
    train_s: float = 0.0
    test_s: float = 0.0


def run_replay(
    events: Sequence[ReplayEvent],
    predictors: Sequence[TaskPredictor],
    split: int,
    *,
    prequential: bool = False,
    unit_info: UnitInfo | None = None,
    n_bins: int = 10,
) -> ReplayReport:
    """Replay ``events`` into every predictor and score held-out predictions.

    Args:
        events: Time-ordered events.
        predictors: Predictors to compare (names must be unique).
        split: Index of the first test event.
        prequential: Also learn from test batches after predicting them.
        unit_info: Supplies each family's composition rule (default ``all``).
        n_bins: Reliability-diagram bins.
    """
    names = [p.name for p in predictors]
    if len(set(names)) != len(names):
        raise ValueError(f"predictor names must be unique: {names}")
    col = {p.name: _Collected() for p in predictors}
    n_train = n_test = 0
    for idx, event in enumerate(events):
        if idx == split:
            for pred in predictors:
                t0 = time.perf_counter()
                pred.finalize()
                col[pred.name].train_s += time.perf_counter() - t0
        if isinstance(event, AdvanceEvent):
            for pred in predictors:
                pred.advance(event.policy_version, event.train_steps, event.parent)
            continue
        usable = [r for r in event.results if r.usable_for_learning]
        if idx < split:
            n_train += len(usable)
            for pred in predictors:
                t0 = time.perf_counter()
                pred.observe(event.results, event.specs)
                col[pred.name].train_s += time.perf_counter() - t0
            continue
        n_test += len(usable)
        for pred in predictors:
            t0 = time.perf_counter()
            _score_batch(pred, usable, event.specs, col[pred.name], idx, unit_info)
            if prequential:
                pred.observe(event.results, event.specs)
            col[pred.name].test_s += time.perf_counter() - t0
    if split >= len(events):
        for pred in predictors:
            pred.finalize()
    reports = {name: _report(c, n_bins) for name, c in col.items()}
    return ReplayReport(
        split=split,
        prequential=prequential,
        n_train_rollouts=n_train,
        n_test_rollouts=n_test,
        predictors=dict(sorted(reports.items())),
    )


def _score_batch(
    pred: TaskPredictor,
    results: Sequence[RolloutResult],
    specs: Mapping[str, VariantSpec],
    c: _Collected,
    event_idx: int,
    unit_info: UnitInfo | None,
) -> None:
    cache: dict[tuple[str, str], float] = {}
    unit_cache: dict[tuple[str, str], dict[str, float]] = {}
    for res in results:
        spec = specs[res.task_id]
        meta = unit_info.family_meta(spec.family) if unit_info is not None else None
        comp = meta.composition if meta is not None else "all"
        key = (spec.variant_id, res.policy_version)
        if key not in cache:
            cache[key] = min(max(pred.predict_pass(spec, res.policy_version), 0.0), 1.0)
        p = cache[key]
        y = pass_outcome(res, spec, comp)
        if y is not None:
            c.p.append(p)
            c.y.append(y)
            c.groups.append(
                [
                    f"repo:{spec.repo_id}",
                    f"family:{spec.family}",
                    f"n:{n_bucket(len(spec.unit_ids))}",
                ]
            )
            gkey = (
                (res.group_id, res.policy_version)
                if res.group_id is not None
                else (spec.variant_id, res.policy_version, str(event_idx))
            )
            c.zv.setdefault(gkey, (p, []))[1].append(y)
        if isinstance(pred, UnitPredictor) and res.units:
            if key not in unit_cache:
                unit_cache[key] = pred.predict_unit_probs(spec, res.policy_version)
            probs = unit_cache[key]
            for ru in res.units:
                if ru.outcome != "error" and ru.unit_id in probs:
                    c.unit_p.append(probs[ru.unit_id])
                    c.unit_y.append(1.0 if ru.outcome == "solved" else 0.0)


def _report(c: _Collected, n_bins: int) -> PredictorReport:
    labels = [g for gs in c.groups for g in gs]
    ps = [p for p, gs in zip(c.p, c.groups, strict=True) for _ in gs]
    ys = [y for y, gs in zip(c.y, c.groups, strict=True) for _ in gs]
    groups = sorted(c.zv)
    return PredictorReport(
        task=summarize(c.p, c.y, n_bins),
        unit=summarize(c.unit_p, c.unit_y, n_bins) if c.unit_p else None,
        reliability=reliability_bins(c.p, c.y, n_bins),
        zero_variance=dict(
            zero_variance_accuracy([c.zv[g][0] for g in groups], [c.zv[g][1] for g in groups])
        ),
        by_group=calibration_by_group(ps, ys, labels, n_bins) if labels else {},
        train_seconds=c.train_s,
        test_seconds=c.test_s,
    )
