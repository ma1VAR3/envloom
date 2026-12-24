"""The HTTP service: a thin FastAPI layer over :class:`~envloom.session.core.OnlineSession`.

``envloom serve`` (``docs/08`` §3) builds the app with :func:`create_app`. Every endpoint maps to
one session call; request and response bodies are the library's pydantic models, so the OpenAPI
document (``/openapi.json``) is generated from them. Authentication is a static bearer token
whose value comes from the environment variable named in ``session.http.token_env`` (never from
the config file). Sessions are thread-safe, so FastAPI's worker threads may call them
concurrently.

Endpoints (all under ``/v1``, all but ``/v1/health`` need the token):

* ``POST /sessions/{name}/propose`` ``{n, timeout}`` → :class:`BatchOut`
* ``POST /sessions/{name}/report`` ``[RolloutResult]`` → :class:`ReportOut`
* ``POST /sessions/{name}/advance`` ``{policy_version, train_steps}`` → ``SessionStatus``
* ``POST /sessions/{name}/holdout`` → :class:`BatchOut` (pending eval-only probes)
* ``POST /sessions/{name}/control`` ``{action, reason}`` (pause/resume/stop) → ``SessionStatus``
* ``GET  /sessions/{name}/status`` → ``SessionStatus``
* ``GET  /tasks/{task_id}`` → the task directory as a gzipped tarball
* ``GET  /predict?session=&task_id=&policy_version=`` → ``Prediction``
"""

import hmac
import io
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, JsonValue

from envloom import __version__
from envloom.difficulty.base import Prediction
from envloom.errors import EnvloomError, NotFoundError, SessionError
from envloom.schemas._base import Record
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import SessionStatus
from envloom.session.base import BatchStatus, TaskBatch, TaskHandle
from envloom.session.core import OnlineSession

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "AdvanceIn",
    "BatchOut",
    "ControlIn",
    "ProposeIn",
    "ReportOut",
    "TaskOut",
    "create_app",
    "task_tarball",
]


class ProposeIn(Record):
    """Body of ``propose``."""

    n: int = Field(ge=1, le=10_000)
    timeout: float | None = Field(default=None, ge=0)
    """Seconds to wait for selected tasks to build (default: ``teacher.prefetch.max_wait_s``)."""


class AdvanceIn(Record):
    """Body of ``advance``."""

    policy_version: str = Field(min_length=1)
    train_steps: int = Field(ge=0)


class ControlIn(Record):
    """Body of ``control``."""

    action: Literal["pause", "resume", "stop"]
    reason: str = ""


class TaskOut(Record):
    """A delivered task: the session's ``TaskHandle`` plus where to download it."""

    task_id: str
    path: str
    """Directory on the server's filesystem (usable when workers share it)."""
    ref: str | None
    download_url: str
    """Relative URL of the task tarball (``GET /v1/tasks/{task_id}``)."""
    group_size: int
    is_eval_only: bool
    metadata: dict[str, JsonValue]


class BatchOut(Record):
    """Answer of ``propose`` and ``holdout``."""

    request_id: str | None
    status: BatchStatus
    tasks: list[TaskOut]


class ReportOut(Record):
    """Answer of ``report``."""

    received: int
    next_seq: int


def _task_out(handle: TaskHandle) -> TaskOut:
    return TaskOut(
        task_id=handle.task_id,
        path=str(handle.path),
        ref=handle.ref,
        download_url=f"/v1/tasks/{handle.task_id}",
        group_size=handle.group_size,
        is_eval_only=handle.is_eval_only,
        metadata=dict(handle.metadata),
    )


def _batch_out(
    batch: Sequence[TaskHandle], status: BatchStatus, request_id: str | None
) -> BatchOut:
    return BatchOut(request_id=request_id, status=status, tasks=[_task_out(h) for h in batch])


def task_tarball(task_dir: Path) -> bytes:
    """The task directory as a deterministic ``.tar.gz`` (sorted entries, zeroed metadata)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for path in sorted(task_dir.rglob("*"), key=lambda p: p.relative_to(task_dir).as_posix()):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                continue
            info = tar.gettarinfo(str(path), arcname=path.relative_to(task_dir).as_posix())
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if path.is_file():
                with path.open("rb") as fh:
                    tar.addfile(info, fh)
            else:
                tar.addfile(info)
    return buf.getvalue()


def create_app(
    ws: "Workspace",
    sessions: Mapping[str, OnlineSession],
    *,
    token: str | None,
) -> FastAPI:
    """Build the HTTP app for ``sessions`` (keyed by name) of ``ws``.

    Args:
        ws: The workspace (task files for downloads).
        sessions: Open sessions to serve; the caller owns and closes them.
        token: Required bearer token; ``None`` disables authentication (tests, trusted
            loopback setups only).
    """
    app = FastAPI(
        title="envloom",
        version=__version__,
        description="Online sessions over HTTP (docs/08 §3).",
    )
    bearer = HTTPBearer(auto_error=False)

    def check_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if token is None:
            return
        given = creds.credentials if creds is not None else ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong bearer token")

    auth = [Depends(check_token)]

    def session(name: str) -> OnlineSession:
        found = sessions.get(name)
        if found is None:
            raise HTTPException(status_code=404, detail=f"session {name!r} is not served here")
        return found

    @app.exception_handler(NotFoundError)
    def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(SessionError)
    def _conflict(_: Request, exc: SessionError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(EnvloomError)
    def _bad(_: Request, exc: EnvloomError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/v1/health")
    def health() -> dict[str, str]:
        """Liveness probe (no token needed)."""
        return {"status": "ok", "version": __version__}

    @app.post("/v1/sessions/{name}/propose", dependencies=auth)
    def propose(name: str, body: ProposeIn) -> BatchOut:
        """Propose and deliver up to ``n`` tasks (``next_batch``)."""
        batch: TaskBatch = session(name).next_batch(body.n, timeout=body.timeout)
        return _batch_out(batch, batch.status, batch.request_id)

    @app.post("/v1/sessions/{name}/report", dependencies=auth)
    def report(name: str, results: list[RolloutResult]) -> ReportOut:
        """Record rollout results."""
        sess = session(name)
        sess.report(results)
        return ReportOut(received=len(results), next_seq=sess.next_seq)

    @app.post("/v1/sessions/{name}/advance", dependencies=auth)
    def advance(name: str, body: AdvanceIn) -> SessionStatus:
        """Move to a new policy version."""
        sess = session(name)
        sess.advance(body.policy_version, body.train_steps)
        return sess.status()

    @app.post("/v1/sessions/{name}/holdout", dependencies=auth)
    def holdout(name: str) -> BatchOut:
        """Pending eval-only probes (report them with ``is_eval_only=true``)."""
        handles = session(name).holdout_tasks()
        return _batch_out(handles, "full" if handles else "empty", None)

    @app.post("/v1/sessions/{name}/control", dependencies=auth)
    def control(name: str, body: ControlIn) -> SessionStatus:
        """Pause, resume or stop proposing."""
        sess = session(name)
        actions: dict[str, Callable[[str], None]] = {
            "pause": sess.pause,
            "resume": sess.resume,
            "stop": sess.stop,
        }
        actions[body.action](body.reason)
        return sess.status()

    @app.get("/v1/sessions/{name}/status", dependencies=auth)
    def status(name: str) -> SessionStatus:
        """Versioned session status (E-07)."""
        return session(name).status()

    @app.get("/v1/tasks/{task_id}", dependencies=auth, response_class=Response)
    def task(task_id: str) -> Response:
        """The materialized task directory as ``application/gzip``."""
        record = ws.catalog.get_task(task_id)
        data = task_tarball(Path(ws.storage.materialize(record.path)))
        return Response(
            content=data,
            media_type="application/gzip",
            headers={"Content-Disposition": f'attachment; filename="{task_id}.tar.gz"'},
        )

    @app.get("/v1/predict", dependencies=auth)
    def predict(
        session_name: Annotated[str, Query(alias="session")],
        task_id: str,
        policy_version: str | None = None,
    ) -> Prediction:
        """Predicted outcome of a task for a policy version (current if omitted)."""
        return session(session_name).predict(task_id, policy_version)

    return app
