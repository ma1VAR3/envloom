"""Run a materialized task's verifier through a sandbox, emulating Harbor's flow.

Harbor builds the agent environment (repo base image + task overlay), lets the agent (or the
``oracle``/``nop`` agent) act on ``/app``, uploads the declared artifacts into a separate verifier
container and runs ``tests/test.sh``. Gates reproduce the parts that matter for validation without
Harbor: a container start is emulated by building the base image's ``/app`` from the clean fork
(hidden tests removed) and applying the overlay; the oracle runs ``solution/solve.py`` and
``tests/verify.py`` grades the result against the pristine base copy, all inside one sandbox call
using the image built from ``tests/Dockerfile`` (``docs/11`` §1). This relies on the task
conventions in :mod:`envloom.materialize`.
"""

import json
import shutil
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from envloom.families.base import GateContext
from envloom.materialize.overlay import OVERLAY_DIR, OVERLAY_MANIFEST, emulate_base_tree
from envloom.materialize.verifier_kit import apply_overlay
from envloom.sandbox.base import EnvironmentSpec, ExecRequest
from envloom.schemas.verifier import VerifierOutput

__all__ = ["VerifierRun", "read_task_metadata", "run_task_verifier", "strip_timings"]

_DRIVER = """
import os, subprocess, sys
mode = sys.argv[1]
if mode == "oracle":
    subprocess.run([sys.executable, "solution/solve.py"], check=True)
sys.exit(subprocess.run([sys.executable, "tests/verify.py"]).returncode)
"""


@dataclass(frozen=True, slots=True)
class VerifierRun:
    """Result of one emulated verifier run."""

    output: VerifierOutput | None
    reward_txt: float | None
    duration_s: float
    error: str | None = None
    raw_units_json: str | None = None


def read_task_metadata(task_dir: Path) -> dict[str, Any]:
    """The ``[metadata]`` table of ``task.toml`` (empty if absent)."""
    data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    meta = data.get("metadata", {})
    return dict(meta) if isinstance(meta, dict) else {}


def strip_timings(units_json: str) -> str:
    """Canonical ``units.json`` without wall-clock timings (for determinism comparisons)."""
    data = json.loads(units_json)
    data.pop("timings", None)
    return json.dumps(data, sort_keys=True)


def run_task_verifier(
    task_dir: Path,
    ctx: GateContext,
    *,
    oracle: bool = False,
    modify_app: Callable[[Path], None] | None = None,
) -> VerifierRun:
    """Run ``tests/verify.py`` on the task's ``/app`` tree inside ``ctx.sandbox``.

    Args:
        task_dir: Materialized task directory.
        ctx: Gate context (sandbox and scratch space).
        oracle: Apply the reference solution (``solution/solve.py``) first.
        modify_app: Optional callback that edits the ``/app`` copy before verification (e.g. a
            partial oracle or a deliberately wrong solution).
    """
    work = Path(tempfile.mkdtemp(prefix="gate-", dir=ctx.scratch_dir))
    try:
        repo_id = str(read_task_metadata(task_dir)["repo_id"])
        emulate_base_tree(ctx, repo_id, work / "base")
        shutil.copytree(work / "base", work / "app")
        env = task_dir / "environment"
        apply_overlay(env / OVERLAY_MANIFEST, env / OVERLAY_DIR, work / "app")
        shutil.copytree(task_dir / "tests", work / "tests")
        if oracle:
            shutil.copytree(task_dir / "solution", work / "solution")
        if modify_app is not None:
            modify_app(work / "app")
        image = ctx.sandbox.build(
            EnvironmentSpec(
                dockerfile=(task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8"),
                context_dir=task_dir / "tests",
            )
        )
        out = work / "_out"
        out.mkdir()
        result = ctx.sandbox.exec(
            ExecRequest(
                image=image,
                command=["python", "-c", _DRIVER, "oracle" if oracle else "nop"],
                workdir=work,
                collect=["logs"],
                out_dir=out,
                env={
                    "ENVLOOM_APP_DIR": "app",
                    "ENVLOOM_TESTS_DIR": "tests",
                    "ENVLOOM_LOG_DIR": "logs/verifier",
                    "ENVLOOM_BASE_DIR": "base",
                },
                timeout_s=3600.0,
            )
        )
        units_file = out / "logs" / "verifier" / "units.json"
        reward_file = out / "logs" / "verifier" / "reward.txt"
        if not units_file.is_file():
            tail = (result.stdout + result.stderr)[-1000:]
            return VerifierRun(None, None, result.duration_s, f"no units.json: {tail}")
        raw = units_file.read_text(encoding="utf-8")
        try:
            output = VerifierOutput.model_validate_json(raw)
        except ValidationError as exc:
            return VerifierRun(None, None, result.duration_s, f"invalid units.json: {exc}")
        reward = float(reward_file.read_text().strip()) if reward_file.is_file() else None
        return VerifierRun(output, reward, result.duration_s, raw_units_json=raw)
    finally:
        shutil.rmtree(work, ignore_errors=True)
