"""The default sandbox backend: Harbor-compatible images on local Docker (``docs/17`` §2, D-27).

envloom's own container work (onboarding test runs, validation gates) needs two operations, *build
an image* and *run one command in a fresh container*. Both are done here with the ``docker`` CLI,
invoked with argument lists (never a shell). Images are the same Docker images Harbor's ``docker``
environment runs, so a repository environment built here is reused by Harbor tasks. Agent rollouts
go through :class:`envloom.runner.harbor.HarborRunner` instead, which drives the Harbor CLI.

Isolation rules (AGENTS.md §5, docs/11 §2): the working directory is *copied* into the container
(never bind-mounted), the network is off unless a request asks for it, CPU, memory and process
limits are always set, timed-out containers are killed, and every container is removed afterwards.
"""

import hashlib
import logging
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from envloom.errors import SandboxError
from envloom.ids import canonical_json, sha256_hex
from envloom.sandbox.base import EnvironmentSpec, ExecRequest, ExecResult, ImageRef

__all__ = ["DockerCLI", "HarborSandbox", "SubprocessDockerCLI", "context_digest", "image_tag"]

logger = logging.getLogger(__name__)

#: Path inside the container where ``ExecRequest.workdir`` is copied.
CONTAINER_WORKDIR = "/work"

#: Files never part of a build context hash (written by tools, not content).
_VOLATILE_NAMES = frozenset({".DS_Store", "__pycache__", ".pytest_cache", ".mypy_cache"})

#: Exit codes ``docker`` itself uses for "the container command could not be run".
_DOCKER_RUN_ERRORS = {125: "docker_error", 126: "command_not_executable", 127: "command_not_found"}


@dataclass(frozen=True, slots=True)
class CLIResult:
    """Outcome of one ``docker`` CLI call."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


class DockerCLI(Protocol):
    """Runs one ``docker`` command. Injected so command construction is testable without Docker."""

    def __call__(
        self, args: Sequence[str], *, timeout: float, stdin: str | None = None
    ) -> CLIResult:
        """Run ``docker <args>`` and return its result; must not raise on non-zero exit."""
        ...


class SubprocessDockerCLI:
    """:class:`DockerCLI` backed by :func:`subprocess.run` on a ``docker`` executable."""

    def __init__(self, docker_bin: str = "docker") -> None:
        self.docker_bin = docker_bin

    def __call__(
        self, args: Sequence[str], *, timeout: float, stdin: str | None = None
    ) -> CLIResult:
        """Run ``docker <args>`` with a timeout, capturing output.

        Raises:
            SandboxError: If the ``docker`` executable cannot be found.
        """
        try:
            proc = subprocess.run(
                [self.docker_bin, *args],
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxError(
                f"docker executable {self.docker_bin!r} not found; install Docker or set "
                "backends.sandbox.options.docker_bin"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            return CLIResult(None, _text(exc.stdout), _text(exc.stderr), timed_out=True)
        return CLIResult(proc.returncode, proc.stdout, proc.stderr)


def context_digest(context_dir: Path) -> str:
    """SHA-256 over the sorted relative paths, modes and bytes of a build context.

    Volatile tool files (``__pycache__`` and similar) are skipped so a context that only differs in
    caches hashes the same. Symlinks are hashed by their target text.
    """
    root = context_dir.resolve()
    h = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root)
        if any(part in _VOLATILE_NAMES for part in rel.parts) or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            h.update(b"L\0" + rel.as_posix().encode() + b"\0" + str(path.readlink()).encode())
        elif path.is_file():
            executable = b"x" if path.stat().st_mode & 0o111 else b"-"
            h.update(b"F\0" + rel.as_posix().encode() + b"\0" + executable)
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def image_tag(spec: EnvironmentSpec) -> str:
    """Content-addressed tag ``envloom-<sha12>`` of an environment spec."""
    body = {
        "dockerfile": spec.dockerfile,
        "context": context_digest(spec.context_dir),
        "python": spec.python_version,
        "network_at_build": spec.network_at_build,
    }
    return f"envloom-{sha256_hex(canonical_json(body))[:12]}"


class HarborSandbox:
    """:class:`~envloom.sandbox.base.SandboxBackend` on local Docker (kind ``harbor``).

    Args:
        env: Harbor environment type. Only ``"docker"`` (local Docker) runs envloom's own
            commands; cloud environment providers are used through the Harbor runner.
        docker_bin: The Docker CLI executable.
        build_timeout_s: Timeout of one ``docker build``.
        pids_limit: Maximum number of processes per container (fork-bomb guard).
        cli: Injected Docker CLI (tests); defaults to :class:`SubprocessDockerCLI`.
    """

    name = "harbor"

    def __init__(
        self,
        env: str = "docker",
        *,
        docker_bin: str = "docker",
        build_timeout_s: float = 1800.0,
        pids_limit: int = 4096,
        cli: DockerCLI | None = None,
    ) -> None:
        if env != "docker":
            raise SandboxError(
                "HarborSandbox runs envloom's own commands on local Docker only "
                f"(got env={env!r}); "
                "cloud providers are supported for agent rollouts through the Harbor runner"
            )
        self.env = env
        self.build_timeout_s = build_timeout_s
        self.pids_limit = pids_limit
        self._cli: DockerCLI = cli or SubprocessDockerCLI(docker_bin)

    # ------------------------------------------------------------------ build
    def build(self, spec: EnvironmentSpec) -> ImageRef:
        """Build the image for ``spec`` unless an image with its content tag already exists.

        Raises:
            SandboxError: If the build fails (the message carries the tail of the build log).
        """
        tag = image_tag(spec)
        existing = self._image_id(tag)
        if existing is not None:
            logger.debug("reusing image %s", tag)
            return ImageRef(tag=tag, digest=existing)
        with tempfile.TemporaryDirectory(prefix="envloom-build-") as tmp:
            dockerfile = Path(tmp) / "Dockerfile"
            dockerfile.write_text(spec.dockerfile, encoding="utf-8")
            args = self.build_args(tag, dockerfile, spec)
            logger.info("building image %s", tag)
            result = self._cli(args, timeout=self.build_timeout_s)
        if result.timed_out:
            raise SandboxError(f"docker build of {tag} timed out after {self.build_timeout_s:.0f}s")
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
            raise SandboxError(f"docker build of {tag} failed:\n{tail}")
        digest = self._image_id(tag)
        return ImageRef(tag=tag, digest=digest)

    def build_args(self, tag: str, dockerfile: Path, spec: EnvironmentSpec) -> list[str]:
        """Arguments of the ``docker build`` call (no leading ``docker``)."""
        args = ["build", "--tag", tag, "--file", str(dockerfile), "--label", "envloom=1"]
        if not spec.network_at_build:
            args += ["--network", "none"]
        args.append(str(spec.context_dir))
        return args

    def _image_id(self, tag: str) -> str | None:
        result = self._cli(["image", "inspect", "--format", "{{.Id}}", tag], timeout=60)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return None

    # ------------------------------------------------------------------- exec
    def create_args(self, request: ExecRequest, container: str) -> list[str]:
        """Arguments of the ``docker create`` call for ``request`` (no leading ``docker``)."""
        args = [
            "create",
            "--name",
            container,
            "--label",
            "envloom=1",
            "--network",
            "bridge" if request.network else "none",
            "--cpus",
            str(request.cpus),
            "--memory",
            f"{request.memory_mb}m",
            "--memory-swap",
            f"{request.memory_mb}m",
            "--pids-limit",
            str(self.pids_limit),
            "--workdir",
            CONTAINER_WORKDIR,
        ]
        for key, value in sorted(request.env.items()):
            args += ["--env", f"{key}={value}"]
        args.append(request.image.tag)
        args += request.command
        return args

    def exec(self, request: ExecRequest) -> ExecResult:
        """Run ``request`` in a fresh container and copy ``collect`` paths back.

        Failures of Docker itself (container creation, copying) are reported as ``infra_error``,
        not raised. Raises only :class:`SandboxError` when Docker is not installed.
        """
        container = f"envloom-{uuid.uuid4().hex[:16]}"
        start = time.monotonic()
        try:
            created = self._cli(self.create_args(request, container), timeout=120)
            if created.returncode != 0:
                return _infra("create_failed", created, start)
            copied = self._cli(
                ["cp", f"{request.workdir}/.", f"{container}:{CONTAINER_WORKDIR}"], timeout=600
            )
            if copied.returncode != 0:
                return _infra("copy_in_failed", copied, start)
            ran = self._cli(["start", "--attach", container], timeout=request.timeout_s)
            if ran.timed_out:
                self._cli(["kill", container], timeout=60)
            state = self._cli(
                ["inspect", "--format", "{{.State.ExitCode}} {{.State.OOMKilled}}", container],
                timeout=60,
            )
            duration = time.monotonic() - start
            self._collect(request, container)
            if ran.timed_out:
                return ExecResult(
                    exit_code=None,
                    stdout=ran.stdout,
                    stderr=ran.stderr,
                    duration_s=duration,
                    timed_out=True,
                )
            exit_code, oom = _parse_state(state.stdout)
            if exit_code is None:
                exit_code = ran.returncode
            infra_error = None
            if oom:
                infra_error = "oom_killed"
            elif ran.returncode in _DOCKER_RUN_ERRORS and "Error response from daemon" in (
                ran.stderr
            ):
                infra_error = _DOCKER_RUN_ERRORS[ran.returncode]
            return ExecResult(
                exit_code=exit_code,
                stdout=ran.stdout,
                stderr=ran.stderr,
                duration_s=duration,
                infra_error=infra_error,
            )
        finally:
            self._cli(["rm", "--force", "--volumes", container], timeout=120)

    def _collect(self, request: ExecRequest, container: str) -> None:
        if request.out_dir is None or not request.collect:
            return
        for rel in request.collect:
            if rel.startswith("/") or ".." in Path(rel).parts:
                logger.warning("ignoring unsafe collect path %r", rel)
                continue
            dst = request.out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Copy into a staging dir first: ``docker cp`` of a directory onto an existing
            # directory nests it instead of merging.
            with tempfile.TemporaryDirectory(prefix="envloom-collect-") as tmp:
                staged = Path(tmp) / "x"
                got = self._cli(
                    ["cp", f"{container}:{CONTAINER_WORKDIR}/{rel}", str(staged)], timeout=600
                )
                if got.returncode != 0:
                    continue  # missing outputs are the caller's to interpret
                if staged.is_dir():
                    shutil.copytree(staged, dst, dirs_exist_ok=True)
                elif staged.exists():
                    shutil.copy2(staged, dst)


def _parse_state(text: str) -> tuple[int | None, bool]:
    parts = text.split()
    if len(parts) != 2:
        return None, False
    try:
        return int(parts[0]), parts[1] == "true"
    except ValueError:
        return None, False


def _infra(kind: str, result: CLIResult, start: float) -> ExecResult:
    return ExecResult(
        exit_code=None,
        stdout=result.stdout,
        stderr=result.stderr,
        duration_s=time.monotonic() - start,
        timed_out=result.timed_out,
        infra_error=kind,
    )


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value
