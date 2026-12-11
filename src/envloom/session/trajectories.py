"""The ``trajectory_ref`` convention of rollout results (``docs/17`` §6 E-11).

A rollout's trajectory is either stored in the workspace under
``trajectories/<owner_id>/<rollout_id>.json`` (``owner_id`` is the session ID for online sessions,
the job or calibration run otherwise) in the runner's documented trajectory format, or lives
elsewhere and is referenced by a URI with a scheme (``s3://…``, ``https://…``), which envloom passes
through untouched. Token-level data (token IDs, logprobs) stays outside envloom.
"""

import re

from envloom.errors import EnvloomError

__all__ = ["TRAJECTORIES_PREFIX", "check_trajectory_ref", "trajectory_key"]

#: Storage prefix of workspace-stored trajectories.
TRAJECTORIES_PREFIX = "trajectories/"
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
# Same segment pattern as the runner's shared ``is_trajectory_key`` (switch at integration).
_SEG = r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}"
_SAFE = re.compile(_SEG)


def trajectory_key(owner_id: str, rollout_id: str) -> str:
    """Workspace storage key of a trajectory: ``trajectories/<owner_id>/<rollout_id>.json``.

    Raises:
        EnvloomError: If either ID is not a key segment (``[A-Za-z0-9][A-Za-z0-9._:-]{0,199}``).
    """
    for name, value in (("owner_id", owner_id), ("rollout_id", rollout_id)):
        if not _SAFE.fullmatch(value):
            raise EnvloomError(f"{name} {value!r} cannot be part of a trajectory key")
    return f"{TRAJECTORIES_PREFIX}{owner_id}/{rollout_id}.json"


def check_trajectory_ref(ref: str | None, owner_id: str, rollout_id: str) -> None:
    """Validate a ``trajectory_ref``: ``None``, an external URI, or this rollout's key.

    Raises:
        EnvloomError: If ``ref`` is a workspace key other than
            ``trajectories/<owner_id>/<rollout_id>.json``.
    """
    if ref is None or _SCHEME.match(ref):
        return
    expected = trajectory_key(owner_id, rollout_id)
    if ref != expected:
        raise EnvloomError(
            f"rollout {rollout_id}: trajectory_ref {ref!r} is neither a URI (scheme://...) nor "
            f"the workspace key {expected!r}"
        )
