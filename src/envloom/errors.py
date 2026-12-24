"""Exception hierarchy for envloom.

Every error raised deliberately by envloom derives from :class:`EnvloomError`, so callers can
catch the whole family with one ``except`` clause. Messages should say what went wrong *and* what
to do about it.
"""

from envloom.schemas._base import InfraErrorKind


class EnvloomError(Exception):
    """Base class for all envloom errors."""


class ConfigError(EnvloomError):
    """A configuration file or value is invalid."""


class WorkspaceError(EnvloomError):
    """A workspace is missing, corrupted, locked, or used incorrectly."""


class FamilyNotFoundError(EnvloomError):
    """A task family name is not registered."""


class DuplicateFamilyError(EnvloomError):
    """A task family with the same name is already registered."""


class BudgetExceededError(EnvloomError):
    """An operation would exceed a configured cost budget."""


class ReplayMissError(EnvloomError):
    """An LLM call was not found in the record/replay cache while running in ``replay`` mode."""


class SchemaVersionError(EnvloomError):
    """A persisted object has a schema version this envloom version cannot read."""


class NotFoundError(EnvloomError):
    """A requested object (repo, unit, task, key) does not exist."""


class StorageKeyError(NotFoundError):
    """A storage key does not exist."""


class JobFailedError(EnvloomError):
    """A job failed or was cancelled."""


class SandboxError(EnvloomError):
    """A sandbox backend is misconfigured or unavailable."""


class SandboxInfraError(SandboxError):
    """A sandbox operation failed for infrastructure reasons (D-18).

    Attributes:
        kind: One of the fixed :data:`envloom.schemas._base.InfraErrorKind` values.
    """

    def __init__(self, kind: InfraErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind: InfraErrorKind = kind


class SessionError(EnvloomError):
    """An online session operation is not possible in the session's current state."""


class SessionLeaseError(SessionError):
    """Another writer holds the session's lease, or this writer lost it (``docs/17`` §6 E-06)."""


class ReplayMismatchError(SessionError):
    """Replaying a session's event log produced a different decision than the one recorded."""
