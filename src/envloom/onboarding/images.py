"""Rebuilding a repository's images from Storage (``docs/03`` §2 step 3).

Onboarding records two Dockerfiles. Both images are content-addressed, so rebuilding them on any
machine from the stored files gives the same tags:

1. **env image**: ``repos/<id>/env/Dockerfile`` with build context ``repos/<id>/fork/``
   (dependencies only; tag ``profile.env.env_image_tag``).
2. **repo base image**: ``repos/<id>/base/Dockerfile`` (``FROM <env image tag>``) with build
   context ``repos/<id>/base/context/`` (the renamed fork without hidden tests; tag
   ``profile.env.repo_image_tag``). The tree lives at ``/app``.

Task images are ``FROM <repo base image>`` plus a small overlay; verifiers start from it too.
"""

from envloom.errors import SandboxError
from envloom.onboarding.pipeline import REPO_IMAGE_DIR
from envloom.sandbox.base import EnvironmentSpec, ImageRef, SandboxBackend
from envloom.schemas.repo import RepoProfile
from envloom.storage.base import Storage

__all__ = ["ensure_env_image", "ensure_repo_image"]


def ensure_env_image(storage: Storage, sandbox: SandboxBackend, profile: RepoProfile) -> ImageRef:
    """Build (or reuse) the env image of an onboarded repository.

    Raises:
        SandboxError: If onboarding recorded no environment or the rebuilt tag differs.
    """
    prefix = f"repos/{profile.repo_id}"
    if not profile.env.env_image_tag:
        raise SandboxError(f"{profile.repo_id} has no environment (onboarding could not build it)")
    dockerfile = storage.read_bytes(f"{prefix}/env/Dockerfile").decode()
    image = sandbox.build(
        EnvironmentSpec(
            dockerfile=dockerfile,
            context_dir=storage.materialize(f"{prefix}/fork"),
            python_version=profile.python.version,
        )
    )
    if image.tag != profile.env.env_image_tag:
        raise SandboxError(
            f"rebuilt env image tag {image.tag} != recorded {profile.env.env_image_tag}; "
            "the stored fork or Dockerfile changed"
        )
    return image


def ensure_repo_image(storage: Storage, sandbox: SandboxBackend, profile: RepoProfile) -> ImageRef:
    """Build (or reuse) the repo base image, building the env image first if needed.

    This is what ``ctx.repo_image(repo_id)`` returns to families.

    Raises:
        SandboxError: If the repository has no recorded base image or a tag does not match.
    """
    ensure_env_image(storage, sandbox, profile)
    prefix = f"repos/{profile.repo_id}/{REPO_IMAGE_DIR}"
    if not profile.env.repo_image_tag:
        raise SandboxError(f"{profile.repo_id} has no repo base image")
    image = sandbox.build(
        EnvironmentSpec(
            dockerfile=storage.read_bytes(f"{prefix}/Dockerfile").decode(),
            context_dir=storage.materialize(f"{prefix}/context"),
            python_version=profile.python.version,
        )
    )
    if image.tag != profile.env.repo_image_tag:
        raise SandboxError(
            f"rebuilt repo image tag {image.tag} != recorded {profile.env.repo_image_tag}"
        )
    return image
