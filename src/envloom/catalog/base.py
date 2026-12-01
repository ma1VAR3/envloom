"""The :class:`Catalog` protocol (``docs/17`` §2.2, D-26).

The catalog is an index. Storage plus event logs remain sufficient to rebuild it. All SQL lives in
``envloom.catalog``; other packages only use this protocol and the pydantic schemas.
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
from envloom.schemas.unit import Unit, UnitStatus

__all__ = ["Catalog"]


@runtime_checkable
class Catalog(Protocol):
    """Typed index over repos, units, tasks and rollouts. Every write is transactional."""

    def migrate(self) -> None:
        """Create or upgrade the schema to the current version (idempotent)."""
        ...

    # --- repos ---
    def upsert_repo(self, profile: RepoProfile) -> None:
        """Insert or replace a repository profile."""
        ...

    def get_repo(self, repo_id: str) -> RepoProfile:
        """Return a profile.

        Raises:
            envloom.errors.NotFoundError: If the repo is unknown.
        """
        ...

    def list_repos(self, *, status: RepoStatus | None = None) -> list[RepoProfile]:
        """Repositories, optionally filtered by status, sorted by ``repo_id``."""
        ...

    def set_repo_status(
        self, repo_id: str, status: RepoStatus, *, holdout: bool | None = None
    ) -> None:
        """Update a repository's status (and optionally its holdout flag)."""
        ...

    # --- units ---
    def upsert_units(self, units: Sequence[Unit]) -> None:
        """Insert or replace units (keyed by ``unit_id``)."""
        ...

    def get_units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Return units in the order requested.

        Raises:
            envloom.errors.NotFoundError: If any ID is unknown.
        """
        ...

    def list_units(
        self,
        *,
        repo_id: str | None = None,
        family: str | None = None,
        status: UnitStatus | None = None,
    ) -> list[Unit]:
        """Units matching all given filters, sorted by ``unit_id``."""
        ...

    # --- tasks ---
    def upsert_task(self, task: Task) -> None:
        """Insert or replace a materialized task record."""
        ...

    def get_task(self, task_id: str) -> Task:
        """Return a task record.

        Raises:
            envloom.errors.NotFoundError: If the task is unknown.
        """
        ...

    def find_task(self, variant_id: str) -> Task | None:
        """The task materialized for a variant, if any."""
        ...

    # --- observations ---
    def add_rollouts(self, results: Sequence[RolloutResult]) -> None:
        """Append rollout results (idempotent per ``rollout_id``)."""
        ...

    def list_rollouts(
        self, *, task_id: str | None = None, policy_version: str | None = None
    ) -> list[RolloutResult]:
        """Rollouts matching all given filters, in insertion order."""
        ...
