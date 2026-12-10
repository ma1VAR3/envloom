"""Small helpers shared by the family gates of ``testwrite`` and ``reconstruct``.

Verifier runs go through the family-agnostic :mod:`envloom.gates.harness` (one emulation of
Harbor's agent/verifier flow for every family); this module only holds spec loading, result
construction and tree scans.
"""

import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from envloom.schemas.task import GateResult
from envloom.schemas.verifier import VerifierOutput

__all__ = [
    "comparable",
    "forbidden_paths",
    "gate_result",
    "load_task_spec",
    "scan_tree_for",
]


def load_task_spec(task_dir: Path) -> dict[str, Any]:
    """The verifier-side ``tests/spec.json`` of a materialized task."""
    data: dict[str, Any] = json.loads((task_dir / "tests" / "spec.json").read_text("utf-8"))
    return data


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
