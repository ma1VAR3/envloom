"""Fixtures for session tests: small synthetic workspaces and a simulated trainer loop."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from envloom.config.loading import deep_merge
from envloom.schemas.rollout import RolloutResult
from envloom.session.core import OnlineSession
from envloom.sim import (
    SimulatedStudent,
    SimWorld,
    StudentConfig,
    WorldConfig,
    create_synthetic_workspace,
)
from envloom.workspace import Workspace
from tests.session.teacher_stub import stub_factory

WORLD = WorldConfig(seed=11, n_repos=3, units_per_repo=12)
WORLD_HOLDOUT = WorldConfig(seed=12, n_repos=4, units_per_repo=10)

#: Session settings that make runs deterministic across processes: no background prefetch, and
#: next_batch waits for the tasks it selected (so readiness never depends on timing).
SYNC = {"teacher": {"prefetch": {"per_repo": 0, "max_wait_s": 30.0}, "group_size": 4}}

WsFactory = Callable[..., Workspace]


def ws_config(tmp_path: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Workspace settings with a private cache and no default sinks."""
    base: dict[str, Any] = {
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
        "backends": {"sinks": []},
    }
    return deep_merge(base, extra or {})


@pytest.fixture
def make_ws(tmp_path: Path) -> Iterator[WsFactory]:
    """Create synthetic workspaces under ``tmp_path`` (closed at teardown)."""
    opened: list[Workspace] = []

    def make(
        name: str = "ws", world: WorldConfig = WORLD, extra: dict[str, Any] | None = None
    ) -> Workspace:
        ws = create_synthetic_workspace(tmp_path / name, world, config=ws_config(tmp_path, extra))
        opened.append(ws)
        return ws

    yield make
    for ws in opened:
        ws.close()


def open_stub(ws: Workspace, name: str = "run", **kwargs: Any) -> OnlineSession:
    """``ws.session`` with the stub teacher, starting at the student's first version."""
    kwargs.setdefault("policy_version", "sim-v0")
    return ws.session(name, teacher=stub_factory, **kwargs)


def train_steps(
    sess: OnlineSession,
    ws: Workspace,
    student: SimulatedStudent,
    steps: int,
    *,
    batch: int = 4,
    timeout: float | None = None,
) -> list[RolloutResult]:
    """Run ``steps`` trainer steps: next_batch, simulated group rollouts, report, train, advance."""
    out: list[RolloutResult] = []
    source = sess.task_source()
    for _ in range(steps):
        handles = source.next_batch(batch, timeout=timeout)
        results: list[RolloutResult] = []
        for h in handles:
            task = ws.catalog.get_task(h.task_id)
            results.extend(student.rollouts(task, h.group_size))
        sess.report(results)
        student.train(results)
        sess.advance(student.advance(), train_steps=1)
        out.extend(results)
    return out


def student_for(ws: Workspace, seed: int = 3) -> SimulatedStudent:
    """A simulated student over the workspace's world."""
    from envloom.sim import load_world

    world: SimWorld = load_world(ws)
    return SimulatedStudent(world, StudentConfig(seed=seed))
