"""An **unsafe** sandbox that runs commands as host subprocesses (tests and trusted fixtures only).

It isolates nothing: a session is a temporary directory on the host, sandbox paths (``/work``)
map into it, and commands run with the host Python. It exists so the default (Docker-free) test
suite can exercise pipelines end to end on envloom's own fixture repositories. It must never be the
configured default and is only selected by ``backends.sandbox.kind: unsafe_local`` (AGENTS.md §5,
Security). By design it fails :func:`envloom.sandbox.checks.check_network_isolation`.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Self

from envloom.errors import SandboxInfraError
from envloom.ids import sha256_hex
from envloom.sandbox.base import (
    WORKDIR,
    EnvironmentSpec,
    ExecRequest,
    ExecResult,
    ImageRef,
    SandboxSpec,
)
from envloom.sandbox.common import run_request

__all__ = ["LocalSession", "UnsafeLocalSandbox"]


class LocalSession:
    """A host temporary directory standing in for a sandbox's filesystem."""

    def __init__(self, spec: SandboxSpec) -> None:
        self.spec = spec
        self._id = f"local-{uuid.uuid4().hex[:12]}"
        self._root: Path | None = Path(tempfile.mkdtemp(prefix="envloom-unsafe-"))

    @property
    def id(self) -> str:
        """Session identifier."""
        return self._id

    def _map(self, remote: str) -> Path:
        if self._root is None:
            raise SandboxInfraError("sandbox_lost", f"session {self._id} is stopped")
        rel = PurePosixPath(remote)
        parts = rel.parts[1:] if rel.is_absolute() else rel.parts
        if ".." in parts:
            raise SandboxInfraError("other", f"path escapes the sandbox: {remote}")
        return self._root.joinpath(*parts)

    def exec(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 600.0,
    ) -> ExecResult:
        """Run ``command`` as a host subprocess; ``python`` maps to this interpreter."""
        start = time.monotonic()
        try:
            workdir = self._map(cwd or WORKDIR)
        except SandboxInfraError as exc:
            return ExecResult(
                exit_code=None,
                stdout="",
                stderr=str(exc),
                duration_s=0.0,
                infra_error=exc.kind,
                infra_detail=str(exc),
            )
        workdir.mkdir(parents=True, exist_ok=True)
        argv = list(command)
        if argv[0] == "python":
            argv[0] = sys.executable
        full_env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        full_env.update(self.spec.env)
        full_env.update(env or {})
        proc = subprocess.Popen(
            argv,
            cwd=workdir,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            return ExecResult(
                exit_code=None,
                stdout=out,
                stderr=err,
                duration_s=time.monotonic() - start,
                timed_out=True,
            )
        return ExecResult(
            exit_code=proc.returncode, stdout=out, stderr=err, duration_s=time.monotonic() - start
        )

    def put(self, local_path: Path, remote_path: str) -> None:
        """Copy a file, or merge a directory's contents, into the session."""
        dst = self._map(remote_path)
        if local_path.is_dir():
            shutil.copytree(local_path, dst, symlinks=True, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dst)

    def get(self, remote_path: str, local_path: Path) -> bool:
        """Copy a file or directory out of the session; ``False`` if missing."""
        src = self._map(remote_path)
        if src.is_dir():
            shutil.copytree(src, local_path, symlinks=True, dirs_exist_ok=True)
        elif src.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, local_path)
        else:
            return False
        return True

    def stop(self) -> None:
        """Delete the session directory (idempotent)."""
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None

    def __enter__(self) -> Self:
        """Return the session."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the session."""
        self.stop()


class UnsafeLocalSandbox:
    """Runs commands on the host; ``python`` as the first argument maps to this interpreter."""

    name = "unsafe_local"

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        """Return a pseudo image tag derived from the spec; nothing is built."""
        return ImageRef(tag=f"unsafe-local-{sha256_hex(spec.dockerfile.encode())[:12]}")

    def pull(self, ref: str) -> ImageRef:
        """Return a pseudo image for ``ref``; nothing is pulled."""
        digest = ref.split("@", 1)[1] if "@" in ref else None
        return ImageRef(
            tag=f"unsafe-local-{sha256_hex(ref.encode())[:12]}", digest=digest, registry_ref=ref
        )

    def start(self, spec: SandboxSpec) -> LocalSession:
        """Create a session directory."""
        return LocalSession(spec)

    def exec(self, request: ExecRequest) -> ExecResult:
        """Copy ``workdir`` into a session, run the command there and collect outputs."""
        return run_request(self, request)
