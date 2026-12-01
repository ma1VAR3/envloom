"""Family contexts over a real workspace (``docs/04``, ``docs/17`` §2.1).

:class:`WorkspaceContext` implements ``BuildContext``, ``MaterializeContext`` and ``GateContext`` on
top of the workspace's storage, catalog and sandbox. Repository files reach families as local,
read-only copies from the working-set cache, never as workspace paths.
"""

import logging
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self, get_args

import numpy as np
from pydantic import JsonValue

from envloom.errors import WorkspaceError
from envloom.llm.base import LLMClient
from envloom.runner.base import Runner
from envloom.sandbox.base import EnvironmentSpec, ImageRef, SandboxBackend
from envloom.schemas.assets import ONBOARDING_ARTIFACTS, ArtifactName
from envloom.schemas.repo import RepoProfile
from envloom.schemas.unit import Unit
from envloom.seeding import make_rng

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = ["WorkspaceContext", "repo_key"]


def repo_key(repo_id: str, *parts: str) -> str:
    """Storage key under ``repos/<repo_id>/`` (``docs/02`` §3)."""
    return "/".join(("repos", repo_id, *parts))


class WorkspaceContext:
    """Services for one family call: building assets, materializing a variant or running gates.

    The scratch directory is created on first use and deleted by :meth:`close` (or on leaving the
    ``with`` block).
    """

    def __init__(self, ws: "Workspace", family: str) -> None:
        self._ws = ws
        self.family = family
        self._family_config = ws.family_config(family)
        self._scratch: Path | None = None
        self._images: dict[str, ImageRef] = {}
        self.logger = logging.getLogger(f"envloom.families.{family}")

    # --- lifecycle ---
    def close(self) -> None:
        """Delete the scratch directory."""
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- shared services ---
    @property
    def family_config(self) -> Mapping[str, JsonValue]:
        """Effective ``families.<name>`` settings."""
        return self._family_config

    @property
    def scratch_dir(self) -> Path:
        """A private local directory for this call; deleted by :meth:`close`."""
        if self._scratch is None:
            self._scratch = self._ws.local_cache.scratch_dir(prefix=f"{self.family}-")
        return self._scratch

    @property
    def sandbox(self) -> SandboxBackend:
        """The workspace's sandbox backend."""
        return self._ws.sandbox

    def rng(self, *scope: str) -> np.random.Generator:
        """Generator seeded from ``(seed, family, *scope)`` (``docs/09`` §2)."""
        return make_rng(self._ws.config.seed, self.family, *scope)

    def repo(self, repo_id: str) -> RepoProfile:
        """The onboarding profile of a repository."""
        return self._ws.catalog.get_repo(repo_id)

    def repo_dir(self, repo_id: str) -> Path:
        """Local read-only copy of ``repos/<id>/fork``. Copy it before modifying anything."""
        prefix = repo_key(repo_id, "fork")
        if not any(True for _ in self._ws.storage.list_keys(prefix + "/")):
            raise WorkspaceError(f"repository {repo_id} has no fork in storage; onboard it first")
        return self._ws.storage.materialize(prefix)

    def repo_image(self, repo_id: str) -> ImageRef:
        """Build (or reuse) the image of ``repos/<id>/env/Dockerfile``; the fork is the context."""
        if repo_id not in self._images:
            key = repo_key(repo_id, "env", "Dockerfile")
            if not self._ws.storage.exists(key):
                raise WorkspaceError(
                    f"repository {repo_id} has no environment ({key}); onboard it first"
                )
            spec = EnvironmentSpec(
                dockerfile=self._ws.storage.read_bytes(key).decode("utf-8"),
                context_dir=self.repo_dir(repo_id),
                python_version=self.repo(repo_id).python.version,
            )
            self._images[repo_id] = self.sandbox.build(spec)
        return self._images[repo_id]

    def repo_asset(self, repo_id: str, name: ArtifactName) -> Path:
        """Local read-only copy of an onboarding artifact (``envloom.schemas.assets``)."""
        if name not in get_args(ArtifactName):
            raise ValueError(f"unknown onboarding artifact {name!r}")
        key = repo_key(repo_id, ONBOARDING_ARTIFACTS[name])
        dst = self.scratch_dir / "_assets" / repo_id / Path(ONBOARDING_ARTIFACTS[name]).name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(self._ws.storage.read_bytes(key))
            dst.chmod(0o444)
        return dst

    # --- BuildContext ---
    @property
    def llm(self) -> LLMClient | None:
        """LLM client, or ``None`` when all LLM roles are disabled for this family."""
        return self._ws.llm_for(self.family)

    def existing_units(self, repo_id: str) -> list[Unit]:
        """Units of this family already stored for ``repo_id``."""
        return self._ws.catalog.list_units(repo_id=repo_id, family=self.family)

    def save_units(self, units: Sequence[Unit]) -> None:
        """Persist units to the catalog."""
        self._ws.catalog.upsert_units(units)

    # --- MaterializeContext / GateContext ---
    def units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Units by ID, in the order requested."""
        return self._ws.catalog.get_units(unit_ids)

    @property
    def runner(self) -> Runner | None:
        """The workspace's rollout runner, if configured."""
        return self._ws.runner
