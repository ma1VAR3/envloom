"""The repo asset version ``ra-<sha12>`` (``docs/02`` §2), owned by onboarding.

It identifies everything families build on: the pinned source, the fork, the environment and the
onboarding artifacts. It is a pure function of the profile and is deliberately **independent** of
measurements and bookkeeping that vary between otherwise identical runs, so re-onboarding the same
source on another machine gives the same version.

Included fields: ``repo_id``; ``source.url``, ``source.ref``, ``source.archive_sha256``;
``visibility``; ``fork`` (namespace, rename map); ``env.base_image_digest``,
``env.dockerfile_sha256``, ``env.env_image_tag``, ``env.repo_image_tag``,
``env.repo_dockerfile_sha256``, ``env.network``; ``split.seed``, ``split.ratio``;
``artifact_sha256`` (hash of every onboarding artifact: tests_all/visible/hidden, function index,
coverage map, docs index); plus :data:`ONBOARDING_VERSION`.

Excluded: ``status``, ``holdout``, ``timings``, ``source.retrieved_at``, ``tool_version``,
``env.repo_image_digest`` (machine-local image ID), ``python.requires`` (covered by the image
tags), test runtimes, coverage/doc summaries and ``feasibility`` (derived from the artifacts or
from measurements).
"""

from envloom.ids import make_repo_asset_version
from envloom.schemas.repo import RepoProfile

__all__ = ["ONBOARDING_VERSION", "asset_version_body", "repo_asset_version"]

#: Version of the onboarding outputs; bump when artifacts change for the same inputs.
ONBOARDING_VERSION = "2"


def asset_version_body(profile: RepoProfile) -> dict[str, object]:
    """The exact JSON body hashed into the repo asset version."""
    env = profile.env
    return {
        "repo_id": profile.repo_id,
        "source": {
            "url": profile.source.url,
            "ref": profile.source.ref,
            "archive_sha256": profile.source.archive_sha256,
        },
        "visibility": profile.visibility,
        "fork": profile.fork.model_dump(mode="json"),
        "env": {
            "base_image_digest": env.base_image_digest,
            "dockerfile_sha256": env.dockerfile_sha256,
            "env_image_tag": env.env_image_tag,
            "repo_image_tag": env.repo_image_tag,
            "repo_dockerfile_sha256": env.repo_dockerfile_sha256,
            "network": env.network,
        },
        "split": {"seed": profile.split.seed, "ratio": profile.split.ratio},
        "artifacts": dict(sorted(profile.artifact_sha256.items())),
    }


def repo_asset_version(profile: RepoProfile) -> str:
    """``ra-<sha12>`` of an onboarded repository (see the module docstring for the fields)."""
    return make_repo_asset_version(asset_version_body(profile), ONBOARDING_VERSION)
