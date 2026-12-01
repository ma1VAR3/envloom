"""Deterministic Harbor 0.27.0 task writing (``docs/spikes/S1-harbor.md``, ``docs/09`` §3)."""

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from envloom.errors import EnvloomError

__all__ = [
    "HARBOR_SCHEMA_VERSION",
    "Resources",
    "TaskFiles",
    "environment_dockerfile",
    "solve_sh",
    "task_toml",
    "test_sh",
    "verifier_dockerfile",
]

HARBOR_SCHEMA_VERSION = "1.4"
"""``task.toml`` schema written by ``harbor task init`` 0.27.0 (verified 2026-11-30)."""


@dataclass(frozen=True, slots=True)
class Resources:
    """Explicit resources (Harbor 0.27.0 has no defaults for them)."""

    cpus: int = 2
    memory_mb: int = 4096
    storage_mb: int = 10240
    timeout_s: float = 1200.0


@dataclass(slots=True)
class TaskFiles:
    """An in-memory task tree written in sorted order with fixed modes and no timestamps."""

    files: dict[str, tuple[bytes, bool]] = field(default_factory=dict)

    def add(self, path: str, data: bytes | str, *, executable: bool = False) -> None:
        """Add ``path`` (POSIX, relative). Text is encoded as UTF-8 with LF newlines."""
        if path.startswith("/") or ".." in path.split("/"):
            raise EnvloomError(f"task file path must be relative and inside the task: {path!r}")
        raw = data.replace("\r\n", "\n").encode("utf-8") if isinstance(data, str) else data
        self.files[path] = (raw, executable)

    def add_tree(self, prefix: str, tree: Mapping[str, tuple[bytes, bool]]) -> None:
        """Add every file of ``tree`` under ``prefix``."""
        for rel, (data, executable) in tree.items():
            self.add(f"{prefix.rstrip('/')}/{rel}", data, executable=executable)

    def write(self, out_dir: Path) -> None:
        """Write the tree into ``out_dir``, replacing any previous content."""
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        for rel in sorted(self.files):
            data, executable = self.files[rel]
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            dst.chmod(0o755 if executable else 0o644)


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def task_toml(
    *,
    name: str,
    description: str,
    keywords: Sequence[str],
    metadata: Mapping[str, str],
    artifacts: Sequence[str],
    agent: Resources,
    verifier: Resources,
) -> str:
    """Render ``task.toml``: separate no-network verifier, no-network agent, explicit resources."""
    lines = [
        f"schema_version = {_toml_str(HARBOR_SCHEMA_VERSION)}",
        "artifacts = [" + ", ".join(_toml_str(a) for a in artifacts) + "]",
        "",
        "[task]",
        f"name = {_toml_str(name)}",
        'version = "1.0.0"',
        f"description = {_toml_str(description)}",
        "authors = []",
        "keywords = [" + ", ".join(_toml_str(k) for k in keywords) + "]",
        "",
        "[metadata]",
        *(f"{k} = {_toml_str(v)}" for k, v in sorted(metadata.items())),
        "",
        "[verifier]",
        f"timeout_sec = {float(verifier.timeout_s)}",
        'environment_mode = "separate"',
        "",
        "[verifier.environment]",
        'network_mode = "no-network"',
        "build_timeout_sec = 1200.0",
        f"cpus = {verifier.cpus}",
        f"memory_mb = {verifier.memory_mb}",
        f"storage_mb = {verifier.storage_mb}",
        "",
        "[agent]",
        f"timeout_sec = {float(agent.timeout_s)}",
        'network_mode = "no-network"',
        "",
        "[environment]",
        'network_mode = "no-network"',
        "build_timeout_sec = 1200.0",
        f"cpus = {agent.cpus}",
        f"memory_mb = {agent.memory_mb}",
        f"storage_mb = {agent.storage_mb}",
        "",
    ]
    return "\n".join(lines)


def environment_dockerfile(
    image: str,
    overlay_lines: Sequence[str],
    *,
    stages: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> str:
    """Agent image: the repository base image (fork at ``/app``) plus the task overlay."""
    return "\n".join([*stages, f"FROM {image}", "WORKDIR /app", *overlay_lines, *extra, ""])


def verifier_dockerfile(image: str, overlay_lines: Sequence[str] = ()) -> str:
    """Verifier image: repository base image, optional overlay, bundle at ``/tests``."""
    return "\n".join([f"FROM {image}", "WORKDIR /app", *overlay_lines, "COPY . /tests/", ""])


def test_sh() -> str:
    """Verifier entry point; always leaves a ``reward.txt`` behind."""
    return "\n".join(
        [
            "#!/bin/bash",
            "mkdir -p /logs/verifier",
            'PY="$(command -v python3 || command -v python)"',
            '"$PY" -I /tests/verify.py --app /app --tests /tests --logs /logs/verifier',
            "[ -f /logs/verifier/reward.txt ] || echo 0 > /logs/verifier/reward.txt",
            "exit 0",
            "",
        ]
    )


def solve_sh() -> str:
    """Oracle: copy ``solution/files`` over the working tree (``ENVLOOM_APP``, default ``/app``)."""
    return "\n".join(
        [
            "#!/bin/bash",
            "set -euo pipefail",
            'SOL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
            'APP="${ENVLOOM_APP:-/app}"',
            'cp -R "$SOL/files/." "$APP/"',
            "",
        ]
    )
