"""Online sessions (``docs/08`` §1, ``docs/09`` §6, ``docs/17`` §6 E-05..E-12).

Create or resume one with ``Workspace.session(name, policy_version=..., teacher=...)``.
"""

from envloom.session.base import BatchStatus, Session, TaskBatch, TaskHandle, TaskSource
from envloom.session.core import (
    OnlineSession,
    ReplayReport,
    SessionTaskSource,
    open_session,
    replay_session,
)
from envloom.session.engine import TeacherFactory
from envloom.session.trajectories import check_trajectory_ref, trajectory_key

__all__ = [
    "BatchStatus",
    "OnlineSession",
    "ReplayReport",
    "Session",
    "SessionTaskSource",
    "TaskBatch",
    "TaskHandle",
    "TaskSource",
    "TeacherFactory",
    "check_trajectory_ref",
    "open_session",
    "replay_session",
    "trajectory_key",
]
