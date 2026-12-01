"""Repository onboarding: reference → validated ``RepoProfile`` plus indices (``docs/03``)."""

from envloom.onboarding.curated import CuratedRepo, get_curated, list_curated
from envloom.onboarding.pipeline import ONBOARDING_VERSION, OnboardingError, onboard_repo
from envloom.onboarding.sources import RepoRef, parse_ref

__all__ = [
    "ONBOARDING_VERSION",
    "CuratedRepo",
    "OnboardingError",
    "RepoRef",
    "get_curated",
    "list_curated",
    "onboard_repo",
    "parse_ref",
]
