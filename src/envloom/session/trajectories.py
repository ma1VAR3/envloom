"""Validation of the ``trajectory_ref`` of reported rollouts (``docs/17`` §6 E-11).

A rollout's trajectory is either stored in the workspace under
``trajectories/<owner_id>/<rollout_id>.json`` (:func:`envloom.schemas.trajectory_key`; ``owner_id``
is the session ID for online sessions, the job or calibration run otherwise) in the documented
trajectory format (:class:`envloom.schemas.Trajectory`), or lives elsewhere and is referenced by a
URI with a scheme (``s3://…``, ``https://…``), which envloom passes through untouched. Token-level
data (token IDs, logprobs) stays outside envloom.
"""

import re

from envloom.errors import EnvloomError
from envloom.schemas.trajectory import trajectory_key

__all__ = ["check_trajectory_ref"]

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def check_trajectory_ref(ref: str | None, owner_id: str, rollout_id: str) -> None:
    """Validate a ``trajectory_ref``: ``None``, an external URI, or this rollout's key.

    Raises:
        EnvloomError: If ``ref`` is a workspace key other than
            ``trajectories/<owner_id>/<rollout_id>.json``, or the IDs cannot form a key.
    """
    if ref is None or _SCHEME.match(ref):
        return
    try:
        expected = trajectory_key(owner_id, rollout_id)
    except ValueError as exc:
        raise EnvloomError(f"rollout {rollout_id!r}: trajectory_ref {ref!r}: {exc}") from exc
    if ref != expected:
        raise EnvloomError(
            f"rollout {rollout_id}: trajectory_ref {ref!r} is neither a URI (scheme://...) nor "
            f"the workspace key {expected!r}"
        )
