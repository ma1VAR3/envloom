"""Teacher / sampler (``docs/07``)."""

from envloom.teacher.bandit import BanditTeacher, make_teacher
from envloom.teacher.base import (
    Candidate,
    CandidateKind,
    Proposal,
    ProposalRequest,
    Teacher,
    TeacherContext,
    TeacherFactory,
    TeacherHooks,
)
from envloom.teacher.holdout import HoldoutPlan, OverfitDetector, plan_holdout
from envloom.teacher.knobs import KnobMove, KnobSpace
from envloom.teacher.mix import GOAL_FAMILY_WEIGHTS, repo_family_weights, resolve_family_mix

__all__ = [
    "GOAL_FAMILY_WEIGHTS",
    "BanditTeacher",
    "Candidate",
    "CandidateKind",
    "HoldoutPlan",
    "KnobMove",
    "KnobSpace",
    "OverfitDetector",
    "Proposal",
    "ProposalRequest",
    "Teacher",
    "TeacherContext",
    "TeacherFactory",
    "TeacherHooks",
    "make_teacher",
    "plan_holdout",
    "repo_family_weights",
    "resolve_family_mix",
]
