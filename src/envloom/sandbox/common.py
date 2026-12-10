"""Backend-independent sandbox helpers.

:func:`run_request` implements the one-shot :meth:`SandboxBackend.exec` contract on top of the
lifecycle API, so every backend that can start a session gets identical ``exec`` semantics: start
with the request's limits, copy ``workdir`` to ``/work``, run, copy ``collect`` paths back, stop.
"""

import logging
import time
from pathlib import Path, PurePosixPath

from envloom.errors import SandboxInfraError
from envloom.sandbox.base import (
    WORKDIR,
    ExecRequest,
    ExecResult,
    SandboxBackend,
    SandboxSpec,
)

__all__ = ["run_request", "safe_relative"]

logger = logging.getLogger(__name__)

#: Grace period added to a one-shot request's timeout for the sandbox lifetime.
_LIFETIME_MARGIN_S = 900.0


def safe_relative(rel: str) -> bool:
    """Whether ``rel`` is a relative path that stays inside its base directory."""
    path = PurePosixPath(rel)
    return bool(rel) and not path.is_absolute() and ".." not in path.parts


def run_request(backend: SandboxBackend, request: ExecRequest) -> ExecResult:
    """Run an :class:`ExecRequest` through ``backend.start`` (see module docstring)."""
    started = time.monotonic()
    spec = SandboxSpec(
        image=request.image,
        cpus=request.cpus,
        memory_mb=request.memory_mb,
        network=request.network,
        max_lifetime_s=request.timeout_s + _LIFETIME_MARGIN_S,
    )
    try:
        session = backend.start(spec)
    except SandboxInfraError as exc:
        return _infra(exc, started)
    with session:
        try:
            session.put(request.workdir, WORKDIR)
        except SandboxInfraError as exc:
            return _infra(exc, started)
        result = session.exec(
            request.command, cwd=WORKDIR, env=dict(request.env), timeout_s=request.timeout_s
        )
        if request.out_dir is not None:
            for rel in request.collect:
                if not safe_relative(rel):
                    logger.warning("ignoring unsafe collect path %r", rel)
                    continue
                try:
                    session.get(f"{WORKDIR}/{rel}", request.out_dir / Path(rel))
                except SandboxInfraError as exc:
                    logger.warning("collecting %s failed: %s", rel, exc)
    return result


def _infra(exc: SandboxInfraError, started: float) -> ExecResult:
    return ExecResult(
        exit_code=None,
        stdout="",
        stderr=str(exc),
        duration_s=time.monotonic() - started,
        infra_error=exc.kind,
        infra_detail=str(exc)[-2000:],
    )
