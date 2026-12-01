"""An **unsafe** sandbox that runs commands as host subprocesses (tests and trusted fixtures only).

It never isolates anything: it copies ``workdir`` into a temporary directory and runs the command
there with the host Python. It exists so the default (Docker-free) test suite can exercise pipelines
end to end on envloom's own fixture repositories. It must never be the configured default and is
only selected by ``backends.sandbox.kind: unsafe_local`` (AGENTS.md §5, Security).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from envloom.ids import sha256_hex
from envloom.sandbox.base import EnvironmentSpec, ExecRequest, ExecResult, ImageRef

__all__ = ["UnsafeLocalSandbox"]


class UnsafeLocalSandbox:
    """Runs commands on the host; ``python`` as the first argument maps to this interpreter."""

    name = "unsafe_local"

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        """Return a pseudo image tag derived from the spec; nothing is built."""
        return ImageRef(tag=f"unsafe-local-{sha256_hex(spec.dockerfile.encode())[:12]}")

    def exec(self, request: ExecRequest) -> ExecResult:
        """Copy ``workdir`` to a temporary directory, run the command there and collect outputs."""
        command = list(request.command)
        if command[0] == "python":
            command[0] = sys.executable
        with tempfile.TemporaryDirectory(prefix="envloom-unsafe-") as tmp:
            work = Path(tmp) / "work"
            shutil.copytree(request.workdir, work, symlinks=True)
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
            env.update(request.env)
            start = time.monotonic()
            try:
                proc = subprocess.run(
                    command,
                    cwd=work,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=request.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return ExecResult(
                    exit_code=None,
                    stdout=_text(exc.stdout),
                    stderr=_text(exc.stderr),
                    duration_s=time.monotonic() - start,
                    timed_out=True,
                )
            duration = time.monotonic() - start
            if request.out_dir is not None:
                for rel in request.collect:
                    src = work / rel
                    dst = request.out_dir / rel
                    if src.is_dir():
                        shutil.copytree(src, dst, dirs_exist_ok=True)
                    elif src.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
        return ExecResult(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_s=duration,
        )


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value
