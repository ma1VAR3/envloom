"""The default sandbox backend: Harbor-compatible images on local Docker (``docs/17`` §2, D-27).

Everything goes through the ``docker`` CLI with argument lists (never a host shell): content-hashed
image builds, registry pulls, and sessions. A session is a detached container whose main process
is ``sleep <max_lifetime_s>``; commands run with ``docker exec`` and files move with ``docker cp``.
Images are plain Docker images that Harbor's ``docker`` environment runs too. Agent rollouts go
through :class:`envloom.runner.harbor.HarborRunner` instead, which drives the Harbor CLI.

Isolation rules (AGENTS.md §5, docs/11 §2): files are *copied* in (never bind-mounted), the
network is off unless requested, CPU, memory and process limits are always set, timed-out commands
are killed, and every container is removed on stop (or by ``--rm`` when its lifetime ends).
Images need ``/bin/sh`` and ``sleep`` (all Debian/Alpine-based Python images have them).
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
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Protocol, Self

from envloom.errors import SandboxError, SandboxInfraError
from envloom.ids import canonical_json, sha256_hex
from envloom.sandbox.base import (
    WORKDIR,
    EnvironmentSpec,
    ExecRequest,
    ExecResult,
    ImageRef,
    SandboxSpec,
)
from envloom.sandbox.common import run_request
from envloom.schemas._base import InfraErrorKind

__all__ = [
    "DockerCLI",
    "DockerSession",
    "HarborSandbox",
    "SubprocessDockerCLI",
    "context_digest",
    "image_tag",
]

logger = logging.getLogger(__name__)

#: Files never part of a build context hash (written by tools, not content).
_VOLATILE_NAMES = frozenset({".DS_Store", "__pycache__", ".pytest_cache", ".mypy_cache"})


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
    """SHA-256 over the sorted relative paths and bytes of a build context.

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
            # File modes are not hashed: storage backends need not preserve them, and an image
            # rebuilt from a materialized copy must get the same tag.
            h.update(b"F\0" + rel.as_posix().encode() + b"\0")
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
            # A build that hangs for the whole timeout is a stuck daemon, not a bad Dockerfile.
            raise SandboxInfraError(
                "provider_error",
                f"docker build of {tag} timed out after {self.build_timeout_s:.0f}s",
            )
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
            kind: InfraErrorKind = "provider_error" if _daemon_down(tail) else "image_build"
            raise SandboxInfraError(kind, f"docker build of {tag} failed:\n{tail}")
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

    # ------------------------------------------------------------------- pull
    def pull(self, ref: str) -> ImageRef:
        """Pull a registry image (``name@sha256:…`` recommended) unless it is already present.

        Raises:
            SandboxInfraError: Kind ``image_pull`` if the pull fails.
        """
        existing = self._image_id(ref)
        if existing is None:
            result = self._cli(["pull", "--quiet", ref], timeout=self.build_timeout_s)
            if result.returncode != 0:
                raise SandboxInfraError(
                    "image_pull", f"docker pull {ref} failed: {result.stderr.strip()[-1000:]}"
                )
            existing = self._image_id(ref)
        digest = ref.split("@", 1)[1] if "@" in ref else existing
        return ImageRef(tag=ref, digest=digest, registry_ref=ref)

    # ------------------------------------------------------------------ start
    def run_args(self, spec: SandboxSpec, container: str) -> list[str]:
        """Arguments of the ``docker run`` call that starts a session (no leading ``docker``).

        The container's main process is ``sleep <max_lifetime_s>`` with ``--rm``, so a session
        that is never stopped removes itself when its lifetime ends.
        """
        args = [
            "run",
            "--detach",
            "--rm",
            "--pull",
            "never",
            "--name",
            container,
            "--label",
            "envloom=1",
            "--network",
            "bridge" if spec.network else "none",
            "--cpus",
            str(spec.cpus),
            "--memory",
            f"{spec.memory_mb}m",
            "--memory-swap",
            f"{spec.memory_mb}m",
            "--pids-limit",
            str(self.pids_limit),
            "--workdir",
            WORKDIR,
        ]
        for key, value in sorted(spec.env.items()):
            args += ["--env", f"{key}={value}"]
        args += ["--entrypoint", "sleep", spec.image.tag, f"{int(spec.max_lifetime_s)}"]
        return args

    def start(self, spec: SandboxSpec) -> "DockerSession":
        """Start a detached container that lives until stopped or ``max_lifetime_s`` passes.

        Raises:
            SandboxInfraError: Kind ``sandbox_start`` if Docker cannot start it.
        """
        container = f"envloom-{uuid.uuid4().hex[:16]}"
        result = self._cli(self.run_args(spec, container), timeout=300)
        if result.returncode != 0:
            self._cli(["rm", "--force", container], timeout=120)
            raise SandboxInfraError(
                "provider_error" if _daemon_down(result.stderr) else "sandbox_start",
                f"docker run failed: {result.stderr.strip()[-1000:]}",
            )
        return DockerSession(self._cli, container)

    # ------------------------------------------------------------------- exec
    def exec(self, request: ExecRequest) -> ExecResult:
        """One-shot run: start → copy ``workdir`` in → exec → collect → stop."""
        return run_request(self, request)


_DAEMON_DOWN_MARKERS = (
    "error during connect",
    "Cannot connect to the Docker daemon",
    "failed to connect to the docker API",
    "Is the docker daemon running",
)


def _daemon_down(text: str) -> bool:
    return any(marker in text for marker in _DAEMON_DOWN_MARKERS)


_LOST_MARKERS = ("No such container", "is not running", "cannot exec in a stopped")


class DockerSession:
    """A running container driven through ``docker exec`` and ``docker cp``."""

    def __init__(self, cli: DockerCLI, container: str) -> None:
        self._cli = cli
        self._container = container
        self._stopped = False
        self._seq = 0

    @property
    def id(self) -> str:
        """The container name."""
        return self._container

    def _lost(self, result: CLIResult) -> bool:
        return any(marker in result.stderr for marker in _LOST_MARKERS)

    def exec(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 600.0,
    ) -> ExecResult:
        """Run ``command``; a timed-out process is killed by PID and the session stays usable."""
        start = time.monotonic()
        if self._stopped:
            return _lost_result("session is stopped", start)
        self._seq += 1
        pidfile = f"/tmp/.envloom-exec-{self._seq}.pid"
        args = ["exec"]
        if cwd is not None:
            args += ["--workdir", cwd]
        for key, value in sorted((env or {}).items()):
            args += ["--env", f"{key}={value}"]
        # ``sh`` records the PID and then execs the command, so a timeout can kill exactly it.
        args += [self._container, "sh", "-c", f'echo $$ > {pidfile}; exec "$@"', "sh", *command]
        ran = self._cli(args, timeout=timeout_s)
        duration = time.monotonic() - start
        if ran.timed_out:
            kill = f"kill -9 -$(cat {pidfile}) 2>/dev/null; kill -9 $(cat {pidfile}) 2>/dev/null"
            self._cli(["exec", self._container, "sh", "-c", kill], timeout=60)
            return ExecResult(
                exit_code=None,
                stdout=ran.stdout,
                stderr=ran.stderr,
                duration_s=duration,
                timed_out=True,
            )
        if ran.returncode != 0 and self._lost(ran):
            return _lost_result(ran.stderr.strip(), start)
        infra: InfraErrorKind | None = None
        detail = ""
        if ran.returncode == 137 and self._oom_killed():
            infra, detail = "resource_exhausted", "killed by the out-of-memory killer"
        return ExecResult(
            exit_code=ran.returncode,
            stdout=ran.stdout,
            stderr=ran.stderr,
            duration_s=duration,
            infra_error=infra,
            infra_detail=detail,
        )

    def _oom_killed(self) -> bool:
        state = self._cli(
            ["inspect", "--format", "{{.State.OOMKilled}} {{.State.Running}}", self._container],
            timeout=60,
        )
        if state.returncode != 0:
            return True  # the container is gone: the memory limit took it down
        return state.stdout.split()[:1] == ["true"]

    def _check(self, result: CLIResult, what: str) -> None:
        if result.returncode == 0:
            return
        kind: InfraErrorKind = "sandbox_lost" if self._lost(result) else "other"
        raise SandboxInfraError(kind, f"{what} failed: {result.stderr.strip()[-1000:]}")

    def put(self, local_path: Path, remote_path: str) -> None:
        """Copy a file, or merge a directory's contents, into the container."""
        target = remote_path if local_path.is_dir() else str(PurePosixPath(remote_path).parent)
        self._check(
            self._cli(["exec", self._container, "mkdir", "-p", target], timeout=120), "mkdir"
        )
        src = f"{local_path}/." if local_path.is_dir() else str(local_path)
        self._check(
            self._cli(["cp", src, f"{self._container}:{remote_path}"], timeout=900), "docker cp"
        )

    def get(self, remote_path: str, local_path: Path) -> bool:
        """Copy a file or directory out of the container; ``False`` if it does not exist."""
        probe = self._cli(["exec", self._container, "test", "-e", remote_path], timeout=60)
        if probe.returncode != 0:
            if self._lost(probe):
                self._check(probe, "test")
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        # Stage first: ``docker cp`` of a directory onto an existing directory nests it.
        with tempfile.TemporaryDirectory(prefix="envloom-get-") as tmp:
            staged = Path(tmp) / "x"
            self._check(
                self._cli(["cp", f"{self._container}:{remote_path}", str(staged)], timeout=900),
                "docker cp",
            )
            if staged.is_dir():
                shutil.copytree(staged, local_path, symlinks=True, dirs_exist_ok=True)
            elif staged.exists():
                shutil.copy2(staged, local_path)
            else:
                return False
        return True

    def stop(self) -> None:
        """Remove the container (idempotent)."""
        if not self._stopped:
            self._stopped = True
            self._cli(["rm", "--force", "--volumes", self._container], timeout=120)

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


def _lost_result(detail: str, start: float) -> ExecResult:
    return ExecResult(
        exit_code=None,
        stdout="",
        stderr=detail,
        duration_s=time.monotonic() - start,
        infra_error="sandbox_lost",
        infra_detail=detail[-2000:],
    )


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value
