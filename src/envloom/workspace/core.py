"""The :class:`Workspace` facade (``docs/08`` §1, ``docs/02`` §3).

Phase 0 defines the public signatures only; each method states the phase that implements it.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Self

from envloom.schemas.export import ExportSpec
from envloom.schemas.profile import TargetProfile
from envloom.session.base import Session

__all__ = ["Workspace"]


class Workspace:
    """A directory holding repos, assets, tasks, sessions, exports and caches."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def init(cls, root: Path) -> Self:
        """Create a new workspace at ``root`` (Phase 1)."""
        raise NotImplementedError("Workspace.init lands in Phase 1")

    @classmethod
    def open(cls, root: Path) -> Self:
        """Open an existing workspace (Phase 1)."""
        raise NotImplementedError("Workspace.open lands in Phase 1")

    def onboard(self, refs: Sequence[str], *, parallel: int = 4) -> list[str]:
        """Onboard repositories; returns repo IDs (Phase 1, ``docs/03``)."""
        raise NotImplementedError("onboarding lands in Phase 1")

    def accept(self, repo_ids: Sequence[str]) -> None:
        """Accept onboarded repositories for task generation (Phase 1)."""
        raise NotImplementedError("Phase 1")

    def reject(self, repo_ids: Sequence[str]) -> None:
        """Reject onboarded repositories (Phase 1)."""
        raise NotImplementedError("Phase 1")

    def set_holdout(self, repo_ids: Sequence[str]) -> None:
        """Mark repositories as held out (Phase 1, D-09)."""
        raise NotImplementedError("Phase 1")

    def build_assets(self, families: Sequence[str] = ("bugfix",)) -> None:
        """Build asset pools for accepted repositories (Phase 1, ``docs/04``)."""
        raise NotImplementedError("Phase 1")

    def session(
        self,
        name: str,
        *,
        config: Path | None = None,
        seed: int | None = None,
        policy_version: str,
    ) -> Session:
        """Create or resume an online session (Phase 3, ``docs/08`` §1)."""
        raise NotImplementedError("sessions land in Phase 3")

    def calibrate(
        self, profile: TargetProfile, *, preset: str | None = None, budget_usd: float
    ) -> None:
        """Run offline calibration rollouts against ``profile`` (Phase 3)."""
        raise NotImplementedError("Phase 3")

    def export(self, spec: ExportSpec) -> Path:
        """Export an immutable packet; returns its directory (Phase 4, ``docs/08`` §6)."""
        raise NotImplementedError("Phase 4")

    def import_tasks(self, source: str) -> list[str]:
        """Import external Harbor tasks as the ``imported`` family; returns task IDs (Phase 4)."""
        raise NotImplementedError("Phase 4")
