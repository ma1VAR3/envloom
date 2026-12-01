"""The :class:`SandboxBackend` protocol (``docs/17`` §2, D-27).

envloom runs repository code (onboarding test runs, unit validation, gates) only through a sandbox
backend. Agent rollouts go through :class:`envloom.runner.base.Runner`, which may use a backend.
The default implementation uses Harbor 0.27.0 with local Docker (``docs/spikes/S1-harbor.md``).
"""

from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import Field

from envloom.schemas._base import Record

__all__ = ["EnvironmentSpec", "ExecRequest", "ExecResult", "ImageRef", "SandboxBackend"]


class EnvironmentSpec(Record):
    """Everything needed to build a repository's container image; hashed into the image tag."""

    dockerfile: str
    """Dockerfile text. The build context is ``context_dir``."""
    context_dir: Path
    python_version: str = "3.12"
    network_at_build: bool = True
    """Dependency installation needs network; test runs never get it (D-15)."""


class ImageRef(Record):
    """A built image, identified by content (``envloom-<sha12>``) and digest when known."""

    tag: str
    digest: str | None = None


class ExecRequest(Record):
    """Run one command inside a fresh container of ``image``.

    ``workdir`` is copied (never bind-mounted read-write) into the container at ``/work`` so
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
    """Outcome of an :class:`ExecRequest`. ``timed_out`` and infra failures are not exceptions."""

    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float = Field(ge=0.0)
    timed_out: bool = False
    infra_error: str | None = None


@runtime_checkable
class SandboxBackend(Protocol):
    """Builds images and runs commands in isolated containers."""

    name: str

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        """Build (or reuse, keyed by content hash) the image for ``spec``."""
        ...

    def exec(self, request: ExecRequest) -> ExecResult:
        """Run ``request`` and return its result; raises only for misconfiguration."""
        ...
