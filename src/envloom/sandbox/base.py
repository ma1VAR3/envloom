"""The :class:`SandboxBackend` protocol (``docs/17`` §2, D-27).

envloom runs repository code (onboarding test runs, unit validation, gates) only through a sandbox
backend. Agent rollouts go through :class:`envloom.runner.base.Runner`, which may use a backend.
The default implementation uses local Docker with Harbor-compatible images
(``docs/spikes/S1-harbor.md``).

A backend offers two levels:

* **One-shot:** :meth:`SandboxBackend.exec` runs one command on a copy of a local directory and
  copies requested outputs back. Gates and onboarding use it.
* **Lifecycle:** :meth:`SandboxBackend.start` returns a :class:`SandboxSession`, a running
  container that accepts several commands and file transfers until it is stopped. Remote
  container runtimes implement this level; :func:`envloom.sandbox.common.run_request` derives the
  one-shot call from it, so ``exec(request)`` behaves the same on every backend.

Every backend MUST pass :func:`envloom.sandbox.checks.check_network_isolation`: a sandbox started
with ``network=False`` cannot open outbound connections.
"""

from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from pydantic import Field

from envloom.schemas._base import InfraErrorKind, Record

__all__ = [
    "WORKDIR",
    "EnvironmentSpec",
    "ExecRequest",
    "ExecResult",
    "ImageRef",
    "SandboxBackend",
    "SandboxSession",
    "SandboxSpec",
]

#: Directory inside a sandbox where :class:`ExecRequest.workdir` is copied.
WORKDIR = "/work"


class EnvironmentSpec(Record):
    """Everything needed to build a repository's container image; hashed into the image tag."""

    dockerfile: str
    """Dockerfile text. The build context is ``context_dir``."""
    context_dir: Path
    python_version: str = "3.12"
    network_at_build: bool = True
    """Dependency installation needs network; test runs never get it (D-15)."""


class ImageRef(Record):
    """A built or pulled image.

    ``tag`` names the image for the backend that holds it (``envloom-<sha12>`` for built images).
    ``registry_ref`` is a pullable reference (``registry/name@sha256:…``) for pre-built images
    that other machines or remote runtimes can fetch with :meth:`SandboxBackend.pull`.
    """

    tag: str
    digest: str | None = None
    registry_ref: str | None = None


class SandboxSpec(Record):
    """A long-lived sandbox to start (:meth:`SandboxBackend.start`)."""

    image: ImageRef
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)
    network: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    max_lifetime_s: float = Field(default=3600.0, gt=0)
    """The backend stops the sandbox after this long even if :meth:`SandboxSession.stop` is
    never called (crash safety)."""


class ExecRequest(Record):
    """Run one command inside a fresh sandbox of ``image``.

    ``workdir`` is copied (never bind-mounted read-write) into the sandbox at ``/work`` so
    repository code cannot modify the host. Files the command writes under ``/work/<path>`` for each
    entry of ``collect`` are copied back into ``out_dir``.
    """

    image: ImageRef
    command: list[str] = Field(min_length=1)
    workdir: Path
    collect: list[str] = Field(default_factory=list)
    out_dir: Path | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=600.0, gt=0)
    network: bool = False
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=256)


class ExecResult(Record):
    """Outcome of a command. ``timed_out`` and infra failures are not exceptions."""

    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float = Field(ge=0.0)
    timed_out: bool = False
    infra_error: InfraErrorKind | None = None
    """Set when the sandbox itself failed (D-18); the command's own failures are not infra."""
    infra_detail: str = ""
    """Free-text detail of an infra error (backend message), for logs and reports."""


@runtime_checkable
class SandboxSession(Protocol):
    """A running sandbox. Use as a context manager; :meth:`stop` is idempotent."""

    @property
    def id(self) -> str:
        """Backend-specific identifier (container name, remote sandbox ID)."""
        ...

    def exec(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 600.0,
    ) -> ExecResult:
        """Run ``command``; on timeout the process is killed and the session stays usable.

        Infra failures are reported in the result, not raised.
        """
        ...

    def put(self, local_path: Path, remote_path: str) -> None:
        """Copy a local file or directory to ``remote_path`` (created, parents included).

        A directory's *contents* are merged into ``remote_path``.

        Raises:
            envloom.errors.SandboxInfraError: If the copy fails.
        """
        ...

    def get(self, remote_path: str, local_path: Path) -> bool:
        """Copy a remote file or directory to ``local_path``; ``False`` if it does not exist.

        Raises:
            envloom.errors.SandboxInfraError: If the copy fails for another reason.
        """
        ...

    def stop(self) -> None:
        """Stop and remove the sandbox (idempotent)."""
        ...

    def __enter__(self) -> Self:
        """Return the session."""
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the session."""
        ...


@runtime_checkable
class SandboxBackend(Protocol):
    """Builds or pulls images and runs commands in isolated sandboxes."""

    name: str

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        """Build (or reuse, keyed by content hash) the image for ``spec``."""
        ...

    def pull(self, ref: str) -> ImageRef:
        """Make a pre-built, registry-pullable image (``name@sha256:…``) available.

        Raises:
            envloom.errors.SandboxInfraError: If the image cannot be pulled (kind ``image_pull``).
        """
        ...

    def start(self, spec: SandboxSpec) -> SandboxSession:
        """Start a long-lived sandbox.

        Raises:
            envloom.errors.SandboxInfraError: If it cannot be started (kind ``sandbox_start``).
        """
        ...

    def exec(self, request: ExecRequest) -> ExecResult:
        """Run ``request`` and return its result; raises only for misconfiguration.

        Equivalent to start → put ``workdir`` → exec → get ``collect`` → stop
        (:func:`envloom.sandbox.common.run_request`).
        """
        ...
