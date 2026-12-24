"""A ready workspace over a synthetic world: no Docker, no onboarding (E-02).

:func:`create_synthetic_workspace` initializes an ordinary :class:`~envloom.workspace.Workspace`
(any storage and catalog backend) whose configuration enables only the ``synthetic`` family and
stores the :class:`~envloom.sim.world.WorldConfig` under ``families.synthetic.world``. It then
registers the world's repositories as accepted and builds the ``synthetic`` asset pools through the
normal :func:`envloom.workspace.ops.build_family_assets` path, so ``Workspace.sample_specs``, the
difficulty model and the teacher see the same records they see for real repositories.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from envloom.catalog.base import Catalog
from envloom.config.loading import deep_merge
from envloom.errors import EnvloomError
from envloom.events.base import EventSink
from envloom.ids import canonical_json
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec
from envloom.sim.family import SyntheticConfig
from envloom.sim.world import SYNTHETIC_FAMILY, SimWorld, WorldConfig
from envloom.storage.base import Storage
from envloom.workspace import ops
from envloom.workspace.context import repo_key
from envloom.workspace.core import Workspace

__all__ = [
    "create_synthetic_workspace",
    "load_world",
    "materialize_synthetic",
    "synthetic_config",
]


def synthetic_config(
    world: WorldConfig, overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Workspace settings for ``world``: only the ``synthetic`` family, all of the family mix.

    ``overrides`` are merged on top (e.g. ``{"seed": 7}`` or a ``backends`` section).
    """
    base: dict[str, Any] = {
        "families": {SYNTHETIC_FAMILY: {"enabled": True, "world": world.model_dump(mode="json")}},
        "teacher": {"families_mix": {SYNTHETIC_FAMILY: 1.0}},
    }
    merged = deep_merge(base, dict(overrides or {}))
    # ``families`` replaces the defaults instead of extending them: real families have no
    # synthetic repositories to build from.
    merged["families"] = {
        **dict(merged.get("families", {})),
        SYNTHETIC_FAMILY: base["families"][SYNTHETIC_FAMILY],
    }
    return merged


def create_synthetic_workspace(
    location: str | Path,
    world: WorldConfig | SimWorld | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    storage: Storage | None = None,
    catalog: Catalog | None = None,
    sinks: Sequence[EventSink] = (),
) -> Workspace:
    """Create a workspace populated with a synthetic world's repositories and units.

    Args:
        location: Workspace location, as for :meth:`Workspace.init`.
        world: The world (or its config); defaults to ``WorldConfig()``.
        config: Extra settings merged over :func:`synthetic_config`.
        storage: Ready-made storage (e.g. in memory).
        catalog: Ready-made catalog.
        sinks: Extra event sinks.

    Returns:
        The open workspace; the caller closes it.
    """
    sim_world = world if isinstance(world, SimWorld) else SimWorld.generate(world)
    settings = synthetic_config(sim_world.config, config)
    ws = Workspace.init(location, config=settings, storage=storage, catalog=catalog, sinks=sinks)
    try:
        for profile in sim_world.repos:
            ws.storage.write_bytes(
                repo_key(profile.repo_id, "profile.json"),
                canonical_json(profile.model_dump(mode="json")),
            )
            ws.catalog.upsert_repo(profile)
        ops.build_family_assets(ws, [SYNTHETIC_FAMILY], repo_ids=list(sim_world.repo_ids))
    except BaseException:
        ws.close()
        raise
    return ws


def load_world(ws: Workspace) -> SimWorld:
    """The synthetic world of a workspace, regenerated from ``families.synthetic.world``.

    Raises:
        EnvloomError: If the workspace has no synthetic world.
    """
    cfg = SyntheticConfig.model_validate(dict(ws.family_config(SYNTHETIC_FAMILY)))
    if cfg.world is None:
        raise EnvloomError(f"{ws!r} has no synthetic world (families.synthetic.world)")
    return SimWorld.generate(cfg.world)


def materialize_synthetic(ws: Workspace, spec: VariantSpec) -> Task:
    """Materialize a synthetic spec into a stub task, skipping gates for speed.

    ``ws.materialize(spec)`` works too: the family opts out of the common gates, so only a
    determinism check (a second materialization) runs.
    """
    return ws.materialize(spec, run_gates=False, check_determinism=False)
