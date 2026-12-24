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
* :class:`SimTeacherContext` and :func:`run_teacher_loop` — any teacher (``docs/07``) against a
  simulated student without a workspace, with :class:`UniformTeacher` and :class:`BandStubTeacher`
  as baselines (:mod:`envloom.sim.teaching`).
* :class:`SimulatedRunner` — a rollout runner backed by a simulated student, for batch generation
  and runner-driven sessions on synthetic workspaces.
* :func:`create_synthetic_workspace` — an ordinary workspace populated with a world through the
  ``synthetic`` family plugin (:class:`SyntheticFamily`, registered as an entry point).

Example::

    from envloom.sim import SimulatedStudent, StudentConfig, TrainingCurve, WorldConfig
    from envloom.sim import create_synthetic_workspace, load_world

    with create_synthetic_workspace(tmp_dir, WorldConfig(seed=1)) as ws:
        world = load_world(ws)
        student = SimulatedStudent(world, StudentConfig(seed=2, curve=TrainingCurve()))
        specs = ws.sample_specs("synthetic", world.repo_ids[0], n=4, units_per_task=2)
        results = student.run(specs, group_size=8)
        student.train(results)
        student.advance()

Everything is deterministic from the seeds (``docs/09``).
"""

from envloom.sim.family import (
    MAX_UNITS,
    SyntheticConfig,
    SyntheticFamily,
    render_stub_task,
    stub_task_id,
)
from envloom.sim.runner import SimulatedRunner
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
from envloom.sim.teaching import (
    BandStubTeacher,
    SimTeacherContext,
    TeacherLoopConfig,
    TeacherLoopStats,
    UniformTeacher,
    run_teacher_loop,
    sim_difficulty_model,
)
from envloom.sim.workspace import (
    create_synthetic_workspace,
    load_world,
    materialize_synthetic,
    synthetic_config,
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
    "BandStubTeacher",
    "FixedCurve",
    "GroundTruth",
    "LearningCurve",
    "Misspecification",
    "RegressionTruth",
    "RepoTruth",
    "ScheduledCurve",
    "SimTarget",
    "SimTeacherContext",
    "SimWorld",
    "SimulatedRunner",
    "SimulatedStudent",
    "StudentConfig",
    "SyntheticConfig",
    "SyntheticFamily",
    "SyntheticKnobs",
    "TeacherLoopConfig",
    "TeacherLoopStats",
    "TrainingCurve",
    "UniformTeacher",
    "UnitTruth",
    "VersionTruth",
    "WorldConfig",
    "create_synthetic_workspace",
    "load_value",
    "load_world",
    "materialize_synthetic",
    "render_stub_task",
    "run_teacher_loop",
    "sim_difficulty_model",
    "stub_task_id",
    "synthetic_config",
]
