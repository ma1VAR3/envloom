"""Repository onboarding: reference → validated ``RepoProfile`` plus indices (``docs/03``)."""

from envloom.onboarding.asset_version import asset_version_body, repo_asset_version
from envloom.onboarding.curated import CuratedRepo, get_curated, list_curated
from envloom.onboarding.images import ensure_env_image, ensure_repo_image
from envloom.onboarding.pipeline import (
    ONBOARDING_VERSION,
    REPO_IMAGE_DIR,
    OnboardingError,
    onboard_repo,
)
from envloom.onboarding.sources import RepoRef, parse_ref
from envloom.onboarding.visible import strip_hidden_tests

__all__ = [
    "ONBOARDING_VERSION",
    "REPO_IMAGE_DIR",
    "CuratedRepo",
    "OnboardingError",
    "RepoRef",
    "asset_version_body",
    "ensure_env_image",
    "ensure_repo_image",
    "get_curated",
    "list_curated",
    "onboard_repo",
    "parse_ref",
    "repo_asset_version",
    "strip_hidden_tests",
]
