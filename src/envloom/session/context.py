"""The workspace-backed :class:`~envloom.teacher.base.TeacherContext` of a session (``docs/07`` §6).

What a session's teacher may see is **frozen when the session is created** [DEFAULT] and stored in
``sessions/<id>/context.json`` (:class:`ContextManifest`): the training and holdout repositories,
the families eligible for each of them, the goal, and the archive of materialized valid tasks at
that moment. Accepting a repository or building assets later does not change a running session, so
replaying its event log stays exact. Units are read from the catalog (they are content-addressed
and fixed per repo asset version); the manifest stores a digest per pool to detect a rebuild.

The archive and the ready buffer grow during the session from logged events only (deliveries and
``materialized`` events), never from the live catalog, for the same reason.
"""

import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from pydantic import Field

from envloom.config.models import Goal, TeacherConfig
from envloom.errors import EnvloomError, NotFoundError
from envloom.families.base import KNOB_DRIVEN_KINDS, Family
from envloom.families.registry import get_family
from envloom.onboarding import repo_asset_version
from envloom.schemas._base import Record
from envloom.schemas.task import Task
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.teacher.base import Candidate
from envloom.teacher.mix import resolve_family_mix

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "ContextManifest",
    "WorkspaceTeacherContext",
    "build_manifest",
    "spec_of_task",
]

_log = logging.getLogger(__name__)


def spec_of_task(task: Task, units: Sequence[Unit]) -> VariantSpec | None:
    """Rebuild the variant spec of a task from its units (``None`` if it does not match)."""
    if not units:
        return None
    first = units[0]
    spec = VariantSpec.create(
        repo_id=first.repo_id,
        repo_asset_version=first.repo_asset_version,
        family=first.family,
        family_version=first.family_version,
        unit_ids=task.units,
        knobs=task.knobs,
    )
    return spec if spec.variant_id == task.variant_id else None


class ContextManifest(Record):
    """What a session's teacher sees, frozen at creation (``sessions/<id>/context.json``)."""

    schema_version: int = Field(default=1, ge=1)
    goal: Goal
    training_repos: list[str]
    holdout_repos: list[str]
    eligible: dict[str, list[str]]
    """Families eligible for each repository (enabled, installed, ``Family.eligible``)."""
    archive: list[str]
    """Valid tasks of training repositories when the session was created, sorted."""
    units_digest: dict[str, str]
    """SHA-256 over the sorted unit IDs of each ``<repo_id>/<family>`` pool."""


def _units(ws: "Workspace", repo_id: str, family: str) -> list[Unit]:
    """Validated primary units of the repo's current asset version (no knob-driven kinds)."""
    rav = repo_asset_version(ws.catalog.get_repo(repo_id))
    return [
        u
        for u in ws.catalog.list_units(repo_id=repo_id, family=family, status="validated")
        if u.repo_asset_version == rav and u.kind not in KNOB_DRIVEN_KINDS
    ]


def _digest(units: Sequence[Unit]) -> str:
    return hashlib.sha256("\n".join(sorted(u.unit_id for u in units)).encode()).hexdigest()


def build_manifest(ws: "Workspace", list_tasks: Callable[[], list[Task]]) -> ContextManifest:
    """Freeze the teacher's view of ``ws`` for a new session.

    Args:
        ws: The workspace.
        list_tasks: Returns the catalog's valid tasks (the archive candidates).
    """
    repos = ws.catalog.list_repos(status="accepted")
    training = sorted(r.repo_id for r in repos if not r.holdout)
    holdout = sorted(r.repo_id for r in repos if r.holdout)
    eligible: dict[str, list[str]] = {}
    digests: dict[str, str] = {}
    for repo_id in [*training, *holdout]:
        fams = sorted(f for f, (ok, _) in ws.eligibility(repo_id).items() if ok)
        eligible[repo_id] = fams
        for fam in fams:
            digests[f"{repo_id}/{fam}"] = _digest(_units(ws, repo_id, fam))
    archive: list[str] = []
    training_set = set(training)
    for task in list_tasks():
        units = _task_units(ws, task)
        spec = spec_of_task(task, units)
        if (
            spec is not None
            and spec.repo_id in training_set
            and spec.family in eligible.get(spec.repo_id, [])
            and spec.repo_asset_version == units[0].repo_asset_version
            and f"{spec.repo_id}/{spec.family}" in digests
        ):
            archive.append(task.task_id)
    return ContextManifest(
        goal=ws.config.goal,
        training_repos=training,
        holdout_repos=holdout,
        eligible=eligible,
        archive=sorted(archive),
        units_digest=digests,
    )


def _task_units(ws: "Workspace", task: Task) -> list[Unit]:
    try:
        return ws.catalog.get_units(task.units)
    except NotFoundError:
        return []


class WorkspaceTeacherContext:
    """:class:`~envloom.teacher.base.TeacherContext` over a workspace and a session's state.

    Args:
        ws: The workspace (catalog for units and task records).
        manifest: The session's frozen view.
        teacher_config: Returns the session's current teacher settings (they may change, E-10).
        archive: Returns the session's archive candidates (log-derived).
        ready: Returns the session's ready prefetched candidates (log-derived).
    """

    def __init__(
        self,
        ws: "Workspace",
        manifest: ContextManifest,
        *,
        teacher_config: Callable[[], TeacherConfig],
        archive: Callable[[], Sequence[Candidate]],
        ready: Callable[[], Sequence[Candidate]],
    ) -> None:
        self._ws = ws
        self.manifest = manifest
        self._teacher_config = teacher_config
        self._archive = archive
        self._ready = ready
        self._units: dict[tuple[str, str], list[Unit]] = {}

    def training_repos(self) -> Sequence[str]:
        """Accepted, non-holdout repositories of the session (sorted)."""
        return list(self.manifest.training_repos)

    def holdout_repos(self) -> Sequence[str]:
        """Accepted holdout repositories of the session (sorted)."""
        return list(self.manifest.holdout_repos)

    def family_mix(self) -> Mapping[str, float]:
        """Target family shares from ``teacher.families_mix`` or the goal (sums to 1)."""
        eligible = sorted({f for fams in self.manifest.eligible.values() for f in fams})
        return resolve_family_mix(self.manifest.goal, self._teacher_config(), eligible)

    def families(self, repo_id: str) -> Sequence[str]:
        """Families with a positive share in the mix that are eligible for ``repo_id``."""
        mix = self.family_mix()
        return [f for f in self.manifest.eligible.get(repo_id, []) if mix.get(f, 0.0) > 0]

    def family(self, name: str) -> Family:
        """The registered family plugin."""
        return get_family(name)

    def units(self, repo_id: str, family: str) -> Sequence[Unit]:
        """Validated primary units of the repo's current asset version (cached per session).

        Knob-driven kinds (:data:`envloom.families.base.KNOB_DRIVEN_KINDS`) are left out: knobs
        add them, the teacher never searches over them.
        """
        key = (repo_id, family)
        cached = self._units.get(key)
        if cached is None:
            cached = _units(self._ws, repo_id, family)
            expected = self.manifest.units_digest.get(f"{repo_id}/{family}")
            if expected is not None and _digest(cached) != expected:
                _log.warning(
                    "units of %s/%s changed since the session started; replay may diverge",
                    repo_id,
                    family,
                )
            self._units[key] = cached
        return list(cached)

    def archive(self) -> Sequence[Candidate]:
        """Materialized valid tasks of training repositories (``kind="reuse"``)."""
        return list(self._archive())

    def ready(self) -> Sequence[Candidate]:
        """Prefetched valid tasks not yet delivered."""
        return list(self._ready())

    def spec_for_task(self, task_id: str) -> VariantSpec:
        """The variant spec of a materialized task, rebuilt from the catalog.

        Raises:
            NotFoundError: If the task is unknown or its spec cannot be rebuilt.
        """
        task = self._ws.catalog.get_task(task_id)
        spec = spec_of_task(task, _task_units(self._ws, task))
        if spec is None:
            raise NotFoundError(f"cannot rebuild the variant spec of task {task_id}")
        return spec


def check_manifest_repos(manifest: ContextManifest) -> None:
    """Raise if a session would have nothing to propose from.

    Raises:
        EnvloomError: If there is no training repository with an eligible family.
    """
    if not any(manifest.eligible.get(r) for r in manifest.training_repos):
        raise EnvloomError(
            "no accepted, non-holdout repository with an eligible family: accept repositories "
            "and build their assets before starting a session"
        )
