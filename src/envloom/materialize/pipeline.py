"""The materialization pipeline: family ``materialize`` + determinism + gates → ``Task`` record.

Family-agnostic: it only uses the :class:`~envloom.families.base.Family` protocol and the common
gates. Tasks are content addressed: the directory is moved to ``<out_root>/<task_id>`` and an
existing directory with the same ID is reused as is (``docs/02`` §2, ``docs/09`` §3).
"""

import hashlib
import shutil
import tempfile
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from envloom.families.base import (
    Family,
    Gate,
    GateContext,
    MaterializeContext,
    MaterializeResult,
    uses_common_gates,
)
from envloom.gates.common import common_gates
from envloom.gates.harness import run_task_verifier, strip_timings
from envloom.ids import make_task_id
from envloom.schemas.task import GateResult, Task, TaskResources
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec

__all__ = [
    "MaterializeOutcome",
    "PipelineContext",
    "materialize_variant",
    "spec_of_task",
    "tree_sha256",
]


class PipelineContext(MaterializeContext, GateContext, Protocol):
    """A context usable both for materialization and for gates."""


@dataclass(frozen=True, slots=True)
class MaterializeOutcome:
    """Result of :func:`materialize_variant`."""

    task: Task
    task_dir: Path
    result: MaterializeResult


def tree_sha256(root: Path) -> str:
    """SHA-256 over sorted relative paths and bytes of a directory tree."""
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _resources(task_dir: Path) -> TaskResources:
    data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    env = data.get("environment", {})
    return TaskResources(
        cpus=int(env.get("cpus", 2)),
        memory_mb=int(env.get("memory_mb", 4096)),
        timeout_agent_s=int(data.get("agent", {}).get("timeout_sec", 10800)),
        timeout_verifier_s=int(data.get("verifier", {}).get("timeout_sec", 1200)),
    )


def _determinism(
    family: Family,
    spec: VariantSpec,
    task_id: str,
    task_dir: Path,
    ctx: PipelineContext,
    *,
    run_verifier: bool = True,
) -> GateResult:
    """Materializing again gives the same task ID; the nop verifier is repeatable (``k=2``).

    ``run_verifier=False`` (families without common gates) checks the task ID only.
    """
    start = time.monotonic()
    again = Path(tempfile.mkdtemp(prefix="determinism-", dir=ctx.scratch_dir)) / "task"
    try:
        family.materialize(spec, again, ctx)
        same_id = make_task_id(again) == task_id
    except Exception as exc:  # report, do not raise
        return GateResult(name="determinism", passed=False, details_ref=f"rematerialize: {exc}")
    finally:
        shutil.rmtree(again.parent, ignore_errors=True)
    if not run_verifier:
        return GateResult(
            name="determinism",
            passed=same_id,
            details_ref=None if same_id else "same_task_id=False",
            duration_s=time.monotonic() - start,
        )
    runs = [run_task_verifier(task_dir, ctx) for _ in range(2)]
    raws = [r.raw_units_json for r in runs]
    same_verdict = all(raws) and strip_timings(raws[0] or "") == strip_timings(raws[1] or "")
    detail = "" if same_id and same_verdict else f"same_task_id={same_id} same_units={same_verdict}"
    return GateResult(
        name="determinism",
        passed=same_id and bool(same_verdict),
        details_ref=detail or None,
        duration_s=time.monotonic() - start,
    )


def materialize_variant(
    family: Family,
    spec: VariantSpec,
    ctx: PipelineContext,
    out_root: Path,
    *,
    run_gates: bool = True,
    check_determinism: bool = True,
    gates: Sequence[Gate] | None = None,
    builder_version: str | None = None,
) -> MaterializeOutcome:
    """Materialize ``spec`` with ``family``, run gates and return the catalog ``Task`` record.

    Args:
        family: The family plugin (``spec.family`` must match its name).
        spec: Variant to build. The family may drop units and return a re-derived spec.
        ctx: Context implementing both ``MaterializeContext`` and ``GateContext``.
        out_root: Local directory receiving ``<task_id>/``; callers upload it to ``Storage``.
        run_gates: Run common and family gates (status ``invalid`` if any fails). Families with
            ``common_gates = False`` get only their own gates and a verifier-free determinism
            check (:func:`~envloom.families.base.uses_common_gates`).
        check_determinism: Also run the determinism gate (second materialization and repeated
            nop verification).
        gates: Override the common gates (family gates are always added).
        builder_version: Recorded in the task; defaults to ``envloom@<version>+<family>@<v>``.

    Raises:
        ValueError: If the spec belongs to another family.
        envloom.errors.EnvloomError: Whatever the family raises for invalid specs.
    """
    if spec.family != family.name:
        raise ValueError(f"spec family {spec.family!r} does not match {family.name!r}")
    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=out_root))
    try:
        result = family.materialize(spec, staging / "task", ctx)
        task_id = make_task_id(result.task_dir)
        task_dir = out_root / task_id
        if not task_dir.exists():
            result.task_dir.rename(task_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    result = result.model_copy(update={"task_dir": task_dir})
    results: list[GateResult] = []
    if run_gates:
        common = uses_common_gates(family)
        if gates is None:
            gates = common_gates() if common else ()
        for gate in [*gates, *family.gates()]:
            results.append(gate.check(task_dir, ctx))
        oracle = next((g for g in results if g.name == "oracle"), None)
        if oracle is not None:
            timeout = _resources(task_dir).timeout_verifier_s
            results.append(
                GateResult(
                    name="resources",
                    passed=oracle.duration_s * 2 <= timeout,
                    details_ref=f"oracle {oracle.duration_s:.1f}s, verifier timeout {timeout}s",
                )
            )
        if check_determinism:
            results.append(
                _determinism(family, result.spec, task_id, task_dir, ctx, run_verifier=common)
            )
    if builder_version is None:
        from envloom import __version__

        builder_version = f"envloom@{__version__}+{family.name}@{family.version}"
    task = Task(
        task_id=task_id,
        variant_id=result.spec.variant_id,
        path=f"tasks/{task_id}",
        materialized_at=datetime.now(UTC),
        builder_version=builder_version,
        gates=results,
        status="valid" if all(g.passed for g in results) else "invalid",
        units=list(result.spec.unit_ids),
        knobs=dict(result.spec.knobs),
        reward_modes=list(result.reward_modes),
        resources=_resources(task_dir),
        instruction_sha256=hashlib.sha256((task_dir / "instruction.md").read_bytes()).hexdigest(),
        verifier_sha256=tree_sha256(task_dir / "tests"),
    )
    return MaterializeOutcome(task=task, task_dir=task_dir, result=result)


def spec_of_task(task: Task, units: Sequence[Unit]) -> VariantSpec | None:
    """Rebuild the variant spec of a task from its units (``None`` if it does not match).

    A family may drop masked units and re-derive the spec (``docs/04`` §2), so a task's spec can
    have fewer units than the spec it was requested with; this is the spec it was built from.
    """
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
