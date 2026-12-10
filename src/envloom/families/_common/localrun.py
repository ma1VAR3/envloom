"""Run a materialized task's verifier through ``ctx.sandbox`` (oracle/nop/determinism gates).

This mimics what Harbor does without Docker. A container's ``/app`` is emulated as the repository
fork without hidden tests (the base image) plus the task's overlay. The agent view, optionally
with ``solution/solve.sh`` applied, provides the artifacts; the verifier view receives them and
is graded by ``tests/verify.py``. Code runs only in the sandbox; envloom itself copies files.
"""

import json
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from envloom.families._common.overlay import apply_overlay
from envloom.families._common.repo import Tree, load_indices, read_tree
from envloom.families._common.units import base_tree
from envloom.families.base import GateContext
from envloom.sandbox.base import ExecRequest
from envloom.schemas.task import GateResult
from envloom.schemas.verifier import VerifierOutput

__all__ = [
    "LocalRun",
    "comparable",
    "emulate_container",
    "forbidden_paths",
    "gate_result",
    "load_task_spec",
    "run_task_verifier",
    "scan_tree_for",
]


@dataclass(frozen=True, slots=True)
class LocalRun:
    """Result of one local verifier run; ``output`` is ``None`` if no valid ``units.json``."""

    output: VerifierOutput | None
    duration_s: float
    error: str | None = None


def load_task_spec(task_dir: Path) -> dict[str, Any]:
    """The verifier-side ``tests/spec.json`` of a materialized task."""
    data: dict[str, Any] = json.loads((task_dir / "tests" / "spec.json").read_text("utf-8"))
    return data


def _write_tree(tree: Tree, root: Path) -> None:
    for rel, (data, executable) in sorted(tree.items()):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        dst.chmod(0o755 if executable else 0o644)


def emulate_container(task_dir: Path, ctx: GateContext, which: str, dest: Path) -> Path:
    """Write what a container of ``task_dir`` would hold at ``/app`` into ``dest``.

    ``which`` is ``"environment"`` (agent image) or ``"tests"`` (verifier image). The base image
    is emulated as the fixture fork without hidden tests; then the overlay is applied. Build
    steps beyond the overlay (black-box bytecode) are not emulated.
    """
    spec = load_task_spec(task_dir)
    repo_id = str(spec["repo_id"])
    _write_tree(base_tree(read_tree(ctx.repo_dir(repo_id)), load_indices(ctx, repo_id)), dest)
    manifest = json.loads((task_dir / which / "overlay.json").read_text("utf-8"))
    apply_overlay(dest, task_dir / which / "overlay", manifest)
    return dest


def _upload_artifacts(agent_app: Path, verifier_app: Path, artifacts: list[str]) -> None:
    """Harbor semantics: an existing artifact replaces the path; a missing one is skipped."""
    for rel in artifacts:
        src, dst = agent_app / rel, verifier_app / rel
        if not src.exists():
            continue
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def run_task_verifier(
    task_dir: Path,
    ctx: GateContext,
    *,
    with_solution: bool,
    edit_app: Callable[[Path], None] | None = None,
) -> LocalRun:
    """Grade the agent view of ``task_dir`` (optionally solved/edited) with its verifier.

    Args:
        task_dir: A materialized task directory.
        ctx: Gate context providing the sandbox, the repository and its image.
        with_solution: Apply ``solution/solve.sh`` first (the oracle).
        edit_app: Optional in-process edit of the agent's ``/app`` (file copies only, never
            code execution), applied after the solution.
    """
    spec = load_task_spec(task_dir)
    image = ctx.repo_image(str(spec["repo_id"]))
    timeout = float(spec.get("total_timeout_s", 1200)) + 120.0
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=ctx.scratch_dir) as tmp:
        root = Path(tmp)
        app_dir = emulate_container(task_dir, ctx, "environment", root / "app")
        if with_solution:
            sol_work = root / "sol"
            sol_work.mkdir()
            shutil.copytree(app_dir, sol_work / "app")
            shutil.copytree(task_dir / "solution", sol_work / "solution")
            res = ctx.sandbox.exec(
                ExecRequest(
                    image=image,
                    command=["bash", "solution/solve.sh"],
                    workdir=sol_work,
                    env={"ENVLOOM_APP_DIR": "app"},
                    collect=["app"],
                    out_dir=root / "solved",
                    timeout_s=600.0,
                )
            )
            if res.exit_code != 0:
                return LocalRun(None, time.monotonic() - start, f"solve.sh failed: {res.stderr}")
            shutil.rmtree(app_dir)
            shutil.copytree(root / "solved" / "app", app_dir)
        if edit_app is not None:
            edit_app(app_dir)
        work = root / "verify"
        verifier_app = emulate_container(task_dir, ctx, "tests", work / "app")
        _upload_artifacts(app_dir, verifier_app, [str(a) for a in spec["artifacts"]])
        shutil.copytree(task_dir / "tests", work / "tests")
        res = ctx.sandbox.exec(
            ExecRequest(
                image=image,
                command=[
                    "python",
                    "-I",
                    "tests/verify.py",
                    "--app",
                    "app",
                    "--tests",
                    "tests",
                    "--logs",
                    "logs",
                ],
                workdir=work,
                collect=["logs"],
                out_dir=root / "out",
                timeout_s=timeout,
            )
        )
        units = root / "out" / "logs" / "units.json"
        duration = time.monotonic() - start
        if not units.exists():
            return LocalRun(None, duration, f"no units.json (exit {res.exit_code}): {res.stderr}")
        try:
            return LocalRun(VerifierOutput.model_validate_json(units.read_text("utf-8")), duration)
        except ValidationError as exc:
            return LocalRun(None, duration, f"invalid units.json: {exc}")


def comparable(output: VerifierOutput) -> dict[str, Any]:
    """``units.json`` content without timings, for determinism checks."""
    return output.model_dump(mode="json", exclude={"timings"})


def gate_result(name: str, passed: bool, start: float, reason: str | None = None) -> GateResult:
    """A :class:`GateResult`; failure reasons are kept in ``details_ref`` as plain text."""
    return GateResult(
        name=name,
        passed=passed,
        details_ref=None if passed else reason,
        duration_s=max(0.0, time.monotonic() - start),
    )


def scan_tree_for(
    root: Path, needles: Mapping[str, str], *, normalize: Callable[[str], str] | None = None
) -> list[str]:
    """Files under ``root`` whose (optionally normalized) text contains any needle.

    Returns ``"<path>: <label>"`` findings, sorted. Binary files are scanned as Latin-1 text.
    """
    findings = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        text = path.read_bytes().decode("latin-1")
        if normalize is not None:
            text = normalize(text)
        for label, needle in sorted(needles.items()):
            if needle and needle in text:
                findings.append(f"{path.relative_to(root).as_posix()}: {label}")
    return findings


_FORBIDDEN = frozenset({".git", "__pycache__", ".hg", ".svn"})


def forbidden_paths(root: Path, label: str) -> list[str]:
    """VCS directories and bytecode below ``root`` (they can carry removed code)."""
    return [
        f"{label}/{p.relative_to(root).as_posix()}"
        for p in sorted(root.rglob("*"))
        if p.name in _FORBIDDEN or p.suffix in {".pyc", ".pyo"}
    ]
