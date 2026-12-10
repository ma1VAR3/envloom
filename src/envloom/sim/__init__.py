"""Simulated students and synthetic asset pools (``docs/13`` §E1; E-01, E-02 in ``docs/17`` §6).

``envloom.sim`` lets the difficulty model, the teacher and sessions run without Docker,
onboarding or an agent, against known ground truth:

* :class:`SimWorld` — synthetic repositories and validated units with features, generated from a
  :class:`WorldConfig`; the true success model follows ``docs/06`` §2 (switchable
  :class:`Misspecification` for robustness tests). :attr:`SimWorld.truth` exposes every true
  parameter for recovery metrics.
* :class:`SimulatedStudent` — a seeded learner with a configurable learning curve
  (:class:`FixedCurve`, :class:`ScheduledCurve`, :class:`TrainingCurve`) that rolls out variant
  specs or task records and returns :class:`~envloom.schemas.RolloutResult` records with per-unit
  outcomes; :meth:`~SimulatedStudent.true_theta` and :meth:`~SimulatedStudent.pass_probability` give
  the truth behind them.
* :class:`SyntheticFamily` — the ``synthetic`` family plugin (registered as an entry point).

Everything is deterministic from the seeds (``docs/09``).
"""

from envloom.sim.family import (
    MAX_UNITS,
    SyntheticConfig,
    SyntheticFamily,
    render_stub_task,
    stub_task_id,
)
from envloom.sim.student import (
    FixedCurve,
    LearningCurve,
    ScheduledCurve,
    SimTarget,
    SimulatedStudent,
    StudentConfig,
    TrainingCurve,
    VersionTruth,
)
from envloom.sim.world import (
    SYNTHETIC_FAMILY,
    SYNTHETIC_FAMILY_VERSION,
    GroundTruth,
    Misspecification,
    RegressionTruth,
    RepoTruth,
    SimWorld,
    SyntheticKnobs,
    UnitTruth,
    WorldConfig,
    load_value,
)

__all__ = [
    "MAX_UNITS",
    "SYNTHETIC_FAMILY",
    "SYNTHETIC_FAMILY_VERSION",
    "FixedCurve",
    "GroundTruth",
    "LearningCurve",
    "Misspecification",
    "RegressionTruth",
    "RepoTruth",
    "ScheduledCurve",
    "SimTarget",
    "SimWorld",
    "SimulatedStudent",
    "StudentConfig",
    "SyntheticConfig",
    "SyntheticFamily",
    "SyntheticKnobs",
    "TrainingCurve",
    "UnitTruth",
    "VersionTruth",
    "WorldConfig",
    "load_value",
    "render_stub_task",
    "stub_task_id",
]
