"""Workspace facade, contexts and CLI (``docs/08`` §1, ``docs/17``)."""

import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, JsonValue
from typer.testing import CliRunner

from envloom.catalog import SqlCatalog
from envloom.cli import app
from envloom.errors import ConfigError, NotFoundError, WorkspaceError
from envloom.events import CallbackSink
from envloom.events.bus import new_event
from envloom.families.base import BuildContext, GateContext, MaterializeContext
from envloom.jobs import JobReporter
from envloom.llm import CachedLLMClient
from envloom.sandbox.local import UnsafeLocalSandbox
from envloom.schemas.events import Event, NoteEvent, NotePayload
from envloom.seeding import make_rng
from envloom.storage import FsspecStorage, LocalStorage
from envloom.workspace import CONFIG_KEY, Workspace, repo_key
from tests.catalog.test_contract import make_unit
from tests.fakes import FIXTURES, MINILIB_REPO_ID, minilib_profile


def cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {"resources": {"local_cache_dir": str(tmp_path / "cache")}, **extra}


@pytest.fixture
def ws(tmp_path: Path) -> Any:
    workspace = Workspace.init(
        tmp_path / "ws",
        config=cfg(tmp_path, seed=7, backends={"sandbox": {"kind": "unsafe_local"}}),
    )
    yield workspace
    workspace.close()


def add_minilib(ws: Workspace) -> None:
    ws.catalog.upsert_repo(minilib_profile(status="onboarded"))
    ws.storage.upload_dir(FIXTURES / "repos" / "minilib", repo_key(MINILIB_REPO_ID, "fork"))
    ws.storage.upload_dir(FIXTURES / "indices" / "minilib", repo_key(MINILIB_REPO_ID, "indices"))
    ws.storage.write_bytes(
        repo_key(MINILIB_REPO_ID, "env", "Dockerfile"), b"FROM python:3.12-slim\n"
    )


def test_init_writes_config_and_catalog(tmp_path: Path, ws: Workspace) -> None:
    root = tmp_path / "ws"
    assert (root / CONFIG_KEY).is_file() and (root / "catalog.sqlite").is_file()
    stored = yaml.safe_load((root / CONFIG_KEY).read_text())
    assert stored["seed"] == 7 and "workspace" not in stored
    assert ws.config.workspace.path == str(root)
    with pytest.raises(WorkspaceError, match="already exists"):
        Workspace.init(root, config=cfg(tmp_path))
    with pytest.raises(WorkspaceError, match="no workspace"):
        Workspace.open(tmp_path / "missing", overrides=cfg(tmp_path))


def test_open_merges_overrides(tmp_path: Path, ws: Workspace) -> None:
    ws.close()
    with Workspace.open(tmp_path / "ws", overrides=cfg(tmp_path, goal="bug_fixing")) as again:
        assert again.config.seed == 7 and again.config.goal == "bug_fixing"
        assert isinstance(again.storage, LocalStorage)
        assert isinstance(again.catalog, SqlCatalog)
    with pytest.raises(ConfigError):
        Workspace.open(tmp_path / "ws", overrides=cfg(tmp_path, goal="nonsense"))
    (tmp_path / "ws" / CONFIG_KEY).write_text("- a list\n")
    with pytest.raises(ConfigError, match="mapping"):
        Workspace.open(tmp_path / "ws", overrides=cfg(tmp_path))
    (tmp_path / "ws" / CONFIG_KEY).write_text("seed: [unclosed\n")
    with pytest.raises(ConfigError, match="parse"):
        Workspace.open(tmp_path / "ws", overrides=cfg(tmp_path))


def test_init_from_yaml_file(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg(tmp_path, seed=3)))
    with Workspace.init(tmp_path / "w2", config=path) as w:
        assert w.config.seed == 3


def test_repo_decisions(ws: Workspace) -> None:
    add_minilib(ws)
    ws.accept([MINILIB_REPO_ID])
    assert ws.catalog.get_repo(MINILIB_REPO_ID).status == "accepted"
    ws.set_holdout([MINILIB_REPO_ID])
    repo = ws.catalog.get_repo(MINILIB_REPO_ID)
    assert repo.holdout and repo.status == "accepted"
    ws.reject([MINILIB_REPO_ID])
    assert ws.catalog.get_repo(MINILIB_REPO_ID).status == "rejected"
    with pytest.raises(NotFoundError):
        ws.accept([MINILIB_REPO_ID, "r-nope-00000000"])
    assert ws.catalog.get_repo(MINILIB_REPO_ID).status == "rejected"  # nothing changed
    with pytest.raises(NotFoundError):
        ws.set_holdout(["r-nope-00000000"])


def test_context_implements_family_contexts(ws: Workspace) -> None:
    add_minilib(ws)
    with ws.context("bugfix") as ctx:
        assert isinstance(ctx, BuildContext)
        assert isinstance(ctx, MaterializeContext)
        assert isinstance(ctx, GateContext)
        fork = ctx.repo_dir(MINILIB_REPO_ID)
        assert (fork / "minilib").is_dir() or any(fork.rglob("*.py"))
        index = ctx.repo_asset(MINILIB_REPO_ID, "function_index")
        assert index.read_bytes() == (FIXTURES / "indices/minilib/function_index.json").read_bytes()
        assert ctx.repo_asset(MINILIB_REPO_ID, "function_index") == index
        with pytest.raises(ValueError):
            ctx.repo_asset(MINILIB_REPO_ID, "nope")  # type: ignore[arg-type]
        assert ctx.repo(MINILIB_REPO_ID).name == "minilib"
        assert isinstance(ctx.sandbox, UnsafeLocalSandbox)
        with pytest.raises(WorkspaceError, match="base image"):  # fixture profile has no images
            ctx.repo_image(MINILIB_REPO_ID)
        expected = make_rng(7, "bugfix", "x").integers(1 << 30)
        assert ctx.rng("x").integers(1 << 30) == expected
        ctx.save_units([make_unit(1), make_unit(2, family="testwrite")])
        assert [u.unit_id for u in ctx.existing_units(MINILIB_REPO_ID)] == ["u-000000000001"]
        assert ctx.units(["u-000000000002"])[0].family == "testwrite"
        assert ctx.family_config["enabled"] is True
        assert ctx.runner is None
        assert ctx.llm is not None  # bugfix enables Tier-2 roles by default (docs/10)
        scratch = ctx.scratch_dir
        assert scratch.is_dir()
    assert not scratch.exists()


def test_context_errors_for_repos_without_files(ws: Workspace) -> None:
    ws.catalog.upsert_repo(minilib_profile())
    with ws.context("bugfix") as ctx:
        with pytest.raises(WorkspaceError, match="no fork"):
            ctx.repo_dir(MINILIB_REPO_ID)
        with pytest.raises(WorkspaceError, match="no environment"):
            ctx.repo_image(MINILIB_REPO_ID)


class FamCfg(BaseModel):
    enabled: bool = True
    depth: int = 2


class Fam:
    def config_model(self) -> type[BaseModel]:
        return FamCfg


def test_llm_for_and_family_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    families = {"bugfix": {"enabled": True, "llm": {"naturalize": {"enabled": True}}}}
    with Workspace.init(tmp_path / "w", config=cfg(tmp_path, families=families)) as w:
        assert isinstance(w.llm, CachedLLMClient)
        assert w.llm_for("bugfix") is w.llm
        assert w.llm_for("reconstruct") is None
        bad = {"testwrite": {"depth": "deep"}}  # not a key of the real TestwriteConfig
        with (
            Workspace.init(tmp_path / "w2", config=cfg(tmp_path, families=bad)) as w2,
            pytest.raises(ConfigError, match="testwrite"),
        ):
            w2.family_config("testwrite")
        monkeypatch.setattr("envloom.workspace.core.get_family", lambda name: Fam())
        assert w.family_config("reconstruct") == {"enabled": True, "depth": 2}


def test_jobs_and_events(ws: Workspace) -> None:
    seen: list[Event] = []
    unsubscribe = ws.subscribe(seen.append)

    def body(r: JobReporter) -> JsonValue:
        r.progress(1, 1)
        return 5

    handle = ws.run_job("count", body)
    assert handle.wait(5) == 5
    ws.events.publish(new_event(NoteEvent, NotePayload(text="hi")))
    ws.events.flush(5)
    unsubscribe()
    assert [e.type for e in seen][-1] == "note"
    assert {e.type for e in seen} == {"job_progress", "note"}


def test_many_workspaces_coexist(tmp_path: Path) -> None:
    a = Workspace.init(tmp_path / "a", config=cfg(tmp_path, seed=1))
    b = Workspace.init(
        f"memory://ws-{uuid.uuid4().hex}",
        config=cfg(tmp_path, seed=2, backends={"catalog": {"url": "sqlite://"}, "sinks": []}),
    )
    try:
        assert isinstance(b.storage, FsspecStorage)
        seen_a: list[Event] = []
        seen_b: list[Event] = []
        a.subscribe(seen_a.append)
        b.subscribe(seen_b.append)  # adds a callback sink since none is configured
        assert any(isinstance(s, CallbackSink) for s in b.events.sinks)
        a.catalog.upsert_repo(minilib_profile())
        a.events.publish(new_event(NoteEvent, NotePayload(text="a")))
        a.events.flush(5)
        b.events.flush(5)
        assert len(seen_a) == 1 and seen_b == []
        assert b.catalog.list_repos() == []
        assert (a.config.seed, b.config.seed) == (1, 2)
    finally:
        a.close()
        b.close()
        a.close()


def test_remote_workspace_needs_explicit_catalog(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not local"):
        Workspace.init(f"memory://ws-{uuid.uuid4().hex}", config=cfg(tmp_path))


def test_stubs_name_their_phase(ws: Workspace) -> None:
    with pytest.raises(NotImplementedError, match="Phase 3"):
        ws.calibrate(None, budget_usd=1)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="Phase 4"):
        ws.export(None)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="Phase 4"):
        ws.import_tasks("x")
    assert "file://" in repr(ws)


def test_cli_init_and_migrate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    runner = CliRunner()
    target = tmp_path / "cli-ws"
    result = runner.invoke(app, ["init", str(target)])
    assert result.exit_code == 0, result.output
    assert (target / CONFIG_KEY).is_file()
    again = runner.invoke(app, ["init", str(target)])
    assert again.exit_code == 1 and "already exists" in again.output
    migrated = runner.invoke(app, ["catalog", "migrate", "--workspace", str(target)])
    assert migrated.exit_code == 0 and "up to date" in migrated.output
    missing = runner.invoke(app, ["catalog", "migrate", "-w", str(tmp_path / "none")])
    assert missing.exit_code == 1
