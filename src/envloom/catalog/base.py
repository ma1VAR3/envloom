"""The :class:`Catalog` protocol (``docs/17`` §2.2, D-26).

The catalog is an index. Storage plus event logs remain sufficient to rebuild it. All SQL lives in
``envloom.catalog``; other packages only use this protocol and the pydantic schemas.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import SessionRecord
from envloom.schemas.task import Task, TaskStatus
from envloom.schemas.unit import Unit, UnitStatus

__all__ = ["Catalog", "SessionCatalog"]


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


@runtime_checkable
class SessionCatalog(Protocol):
    """Session index and single-writer leases (``docs/17`` §6 E-05, E-06).

    Optional for catalog plugins: online sessions need it, everything else does not. The in-tree
    :class:`~envloom.catalog.sql.SqlCatalog` implements it. Lease operations are atomic (one
    conditional ``UPDATE``), so two processes can never both hold a lease.
    """

    def create_session(self, record: SessionRecord) -> None:
        """Index a new session.

        Raises:
            envloom.errors.SessionError: If a session with the same name exists.
        """
        ...

    def find_session(self, name: str) -> SessionRecord | None:
        """The session called ``name``, if any."""
        ...

    def list_sessions(self) -> list[SessionRecord]:
        """All sessions, sorted by name."""
        ...

    def set_session_status(self, session_id: str, status: str) -> None:
        """Record a session's lifecycle status (``open``, ``closed``, ...)."""
        ...

    def acquire_session_lease(self, session_id: str, holder: str, ttl_s: float) -> datetime:
        """Take (or renew) the lease for ``holder``; returns its expiry (UTC).

        Succeeds when the lease is free, expired or already held by ``holder``.

        Raises:
            envloom.errors.SessionLeaseError: If another holder has an unexpired lease.
            envloom.errors.NotFoundError: If the session is unknown.
        """
        ...

    def renew_session_lease(self, session_id: str, holder: str, ttl_s: float) -> datetime:
        """Extend the lease of ``holder`` (heartbeat); returns the new expiry.

        Raises:
            envloom.errors.SessionLeaseError: If ``holder`` does not hold the lease any more.
        """
        ...

    def release_session_lease(self, session_id: str, holder: str) -> None:
        """Give the lease up (no effect if ``holder`` does not hold it)."""
        ...

    def session_lease(self, session_id: str) -> tuple[str | None, datetime | None]:
        """Current ``(holder, expires_at)`` of a session's lease."""
        ...

    def list_tasks(self, *, status: TaskStatus | None = None) -> list[Task]:
        """Materialized tasks, optionally filtered by status, sorted by ``task_id``."""
        ...
