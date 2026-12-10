"""Run a materialized task's verifier through a sandbox, emulating Harbor's flow.

Harbor starts the agent environment (repo base image + task overlay), lets the agent (or the
``oracle``/``nop`` agent) act on ``/app``, uploads the task's declared ``artifacts`` into a
**separate** verifier container (repo base image + optional verifier overlay + ``/tests``) and
runs ``tests/test.sh``. Gates reproduce exactly that without Harbor (``docs/11`` §1):

1. the base image's ``/app`` is emulated from the clean fork with hidden tests removed;
2. the agent tree is base + ``environment/overlay``; the oracle runs ``solution/solve.sh`` on it
   inside the sandbox, then an optional in-process edit (file copies only) is applied;
3. the verifier tree is base + ``tests/overlay`` (when present) + the uploaded artifacts (an
   existing artifact replaces the path, a missing one is skipped);
4. ``tests/verify.py`` grades it in the image built from ``tests/Dockerfile``, through the
   ``ENVLOOM_*_DIR`` contract, with the pristine base tree as ``ENVLOOM_BASE_DIR``.

Every family shares this one runner; envloom itself only copies files.
"""

import json
import shutil
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from envloom.families.base import GateContext
from envloom.materialize.overlay import OVERLAY_DIR, OVERLAY_MANIFEST, emulate_base_tree
from envloom.materialize.verifier_kit import apply_overlay
from envloom.sandbox.base import EnvironmentSpec, ExecRequest, ImageRef
from envloom.schemas.verifier import VerifierOutput

__all__ = [
    "VerifierRun",
    "emulate_app",
    "read_task_metadata",
    "read_task_toml",
    "run_task_verifier",
    "strip_timings",
]

_REPO_ROOT = "/app"


@dataclass(frozen=True, slots=True)
class VerifierRun:
    """Result of one emulated verifier run."""

    output: VerifierOutput | None
    reward_txt: float | None
    duration_s: float
    error: str | None = None
    raw_units_json: str | None = None


def read_task_toml(task_dir: Path) -> dict[str, Any]:
    """The parsed ``task.toml`` of a materialized task."""
    return tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))


def read_task_metadata(task_dir: Path) -> dict[str, Any]:
    """The ``[metadata]`` table of ``task.toml`` (empty if absent)."""
    meta = read_task_toml(task_dir).get("metadata", {})
    return dict(meta) if isinstance(meta, dict) else {}


def strip_timings(units_json: str) -> str:
    """Canonical ``units.json`` without wall-clock timings (for determinism comparisons)."""
    data = json.loads(units_json)
    data.pop("timings", None)
    return json.dumps(data, sort_keys=True)


def _artifacts(toml: dict[str, Any]) -> list[str]:
    out = []
    for raw in toml.get("artifacts", []):
        path = str(raw)
        if not path.startswith(_REPO_ROOT + "/"):
            raise ValueError(f"artifact {path!r} is not below {_REPO_ROOT}")
        out.append(path[len(_REPO_ROOT) + 1 :].rstrip("/"))
    return out


def _upload_artifacts(agent_app: Path, verifier_app: Path, artifacts: Sequence[str]) -> None:
    """Harbor semantics: an existing artifact replaces the path; a missing one is skipped."""
    for rel in artifacts:
        src, dst = agent_app / rel, verifier_app / rel
        if not src.exists():
            continue
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        elif dst.exists() or dst.is_symlink():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def emulate_app(task_dir: Path, ctx: GateContext, which: str, dest: Path) -> Path:
    """What ``/app`` holds when a container of ``task_dir`` starts.

    Args:
        task_dir: Materialized task directory.
        ctx: Gate context.
        which: ``"environment"`` (agent container) or ``"tests"`` (verifier container, before
            artifacts are uploaded).
        dest: Directory to write the tree into (must not exist).
    """
    repo_id = str(read_task_metadata(task_dir)["repo_id"])
    emulate_base_tree(ctx, repo_id, dest)
    layer = task_dir / which
    if (layer / OVERLAY_MANIFEST).is_file():
        apply_overlay(layer / OVERLAY_MANIFEST, layer / OVERLAY_DIR, dest)
    return dest


def _build_verifier_image(task_dir: Path, ctx: GateContext) -> ImageRef:
    return ctx.sandbox.build(
        EnvironmentSpec(
            dockerfile=(task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8"),
            context_dir=task_dir / "tests",
        )
    )


def run_task_verifier(
    task_dir: Path,
    ctx: GateContext,
    *,
    oracle: bool = False,
    modify_app: Callable[[Path], None] | None = None,
) -> VerifierRun:
    """Grade the agent view of ``task_dir`` (optionally solved and edited) with its verifier.

    Args:
        task_dir: Materialized task directory.
        ctx: Gate context (sandbox and scratch space).
        oracle: Run the reference solution (``solution/solve.sh``) on the agent tree first.
        modify_app: Optional in-process edit of the agent's ``/app`` (file copies only, never
            code execution), applied after the solution (e.g. a partial oracle or a
            deliberately wrong solution).
    """
    toml = read_task_toml(task_dir)
    verifier_timeout = float(toml.get("verifier", {}).get("timeout_sec", 1800.0))
    work = Path(tempfile.mkdtemp(prefix="gate-", dir=ctx.scratch_dir))
    try:
        image = _build_verifier_image(task_dir, ctx)
        agent = emulate_app(task_dir, ctx, "environment", work / "agent" / "app")
        duration = 0.0
        if oracle:
            shutil.copytree(task_dir / "solution", work / "agent" / "solution")
            solved = ctx.sandbox.exec(
                ExecRequest(
                    image=image,
                    command=["bash", "solution/solve.sh"],
                    workdir=work / "agent",
                    env={"ENVLOOM_APP_DIR": "app"},
                    collect=["app"],
                    out_dir=work / "solved",
                    timeout_s=600.0,
                )
            )
            duration += solved.duration_s
            if solved.exit_code != 0:
                tail = (solved.stdout + solved.stderr)[-1000:]
                return VerifierRun(None, None, duration, f"solve.sh failed: {tail}")
            shutil.rmtree(agent)
            shutil.copytree(work / "solved" / "app", agent, symlinks=True)
        if modify_app is not None:
            modify_app(agent)
        verify = work / "verify"
        emulate_app(task_dir, ctx, "tests", verify / "app")
        _upload_artifacts(agent, verify / "app", _artifacts(toml))
        emulate_base_tree(ctx, str(read_task_metadata(task_dir)["repo_id"]), verify / "base")
        shutil.copytree(task_dir / "tests", verify / "tests")
        out = work / "_out"
        out.mkdir()
        result = ctx.sandbox.exec(
            ExecRequest(
                image=image,
                command=["python", "-I", "tests/verify.py"],
                workdir=verify,
                collect=["logs"],
                out_dir=out,
                env={
                    "ENVLOOM_APP_DIR": "app",
                    "ENVLOOM_TESTS_DIR": "tests",
                    "ENVLOOM_LOG_DIR": "logs/verifier",
                    "ENVLOOM_BASE_DIR": "base",
                },
                timeout_s=verifier_timeout,
            )
        )
        duration += result.duration_s
        units_file = out / "logs" / "verifier" / "units.json"
        reward_file = out / "logs" / "verifier" / "reward.txt"
        if not units_file.is_file():
            tail = (result.stdout + result.stderr)[-1000:]
            return VerifierRun(
                None, None, duration, f"no units.json (exit {result.exit_code}): {tail}"
            )
        raw = units_file.read_text(encoding="utf-8")
        try:
            output = VerifierOutput.model_validate_json(raw)
        except ValidationError as exc:
            return VerifierRun(None, None, duration, f"invalid units.json: {exc}")
        reward = float(reward_file.read_text().strip()) if reward_file.is_file() else None
        return VerifierRun(output, reward, duration, raw_units_json=raw)
    finally:
        shutil.rmtree(work, ignore_errors=True)
