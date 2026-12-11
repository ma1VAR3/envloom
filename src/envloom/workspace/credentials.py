"""Per-workspace credentials for storage and catalog backends (``docs/17`` §6 E-03).

Credentials are passed as an object when a workspace is opened, so each workspace in a process
can use its own keys. They are handed to the backend factories only: never written to
``envloom.yaml``, events, logs or task files, and never read from process-wide state by envloom.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["WorkspaceCredentials"]


@dataclass(frozen=True, slots=True, repr=False)
class WorkspaceCredentials:
    """Secrets for one workspace's backends.

    Attributes:
        storage_options: Extra storage factory options, merged over ``backends.storage.options``
            (e.g. ``{"key": ..., "secret": ...}`` for an S3-compatible store). These are the
            options that configuration refuses.
        catalog_options: Extra catalog factory options (e.g. ``{"password": ...}`` for the SQL
            catalog, or a token for a custom catalog plugin).
    """

    storage_options: Mapping[str, Any] = field(default_factory=dict)
    catalog_options: Mapping[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        # Names only: the values are secrets and must never reach logs or tracebacks.
        return (
            f"WorkspaceCredentials(storage_options={sorted(self.storage_options)}, "
            f"catalog_options={sorted(self.catalog_options)})"
        )
