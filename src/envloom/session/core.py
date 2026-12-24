"""The workspace-backed online session (``docs/08`` §1, ``docs/09`` §6, ``docs/17`` §6 E-05..E-12).

``Workspace.session(name, ...)`` calls :func:`open_session`, which creates a session or resumes the
one with the same name. A session:

* owns a single-writer **lease** in the catalog (E-06; :mod:`envloom.session.lease`);
* records every state change as an event in its **log** in workspace storage, committed as one
  write-once segment per call (E-05, E-22; :mod:`envloom.session.log`), and fans the events out
  to the workspace's sinks through its own event bus, so their ``seq`` is the log's;
* applies events to a deterministic :class:`~envloom.session.engine.SessionEngine` (difficulty
  model, teacher, bookkeeping), so **replaying** the log reproduces every proposal and delivery
  byte for byte (:func:`replay_session`), and **resuming** needs only the latest snapshot plus the
  log tail, from storage alone;
* materializes selected and prefetched specs in the background through the workspace's job
  executor and never blocks ``next_batch`` on them unless asked to (E-09).
"""

import contextlib
import hashlib
import json
import logging
import threading
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml
from pydantic import BaseModel, Field, JsonValue, ValidationError

from envloom import __version__
from envloom.catalog.base import SessionCatalog
from envloom.config.loading import deep_merge
from envloom.config.models import EnvloomConfig, TeacherConfig
from envloom.difficulty.base import FitReport, Prediction
from envloom.difficulty.irt import IrtModel
from envloom.difficulty.prior import GLOBAL_PRIOR_KEY, GlobalPrior
from envloom.errors import (
    ConfigError,
    EnvloomError,
    NotFoundError,
    SessionError,
)
from envloom.events.base import EventSink
from envloom.events.bus import AsyncEventBus, new_event
from envloom.families.registry import get_family
from envloom.ids import canonical_json, make_session_id
from envloom.schemas._base import Record
from envloom.schemas.events import (
    BatchDeliveredEvent,
    BatchDeliveredPayload,
    BudgetExhaustedEvent,
    DeliveredTask,
    Event,
    ExplorationAdjustedEvent,
    HoldoutProbeRequestedEvent,
    HoldoutProbeRequestedPayload,
    MaterializedEvent,
    MaterializedPayload,
    MaterializeFailedEvent,
    MaterializeFailedPayload,
    ModelUpdatedEvent,
    ModelUpdatedPayload,
    PolicyAdvancedEvent,
    PolicyAdvancedPayload,
    ProposalEvent,
    RolloutsReportedEvent,
    RolloutsReportedPayload,
    SessionStartedEvent,
    SessionStartedPayload,
    SessionStateChangedEvent,
    SessionStateChangedPayload,
    SnapshotEvent,
    SnapshotPayload,
    TeacherSettingsChangedEvent,
    TeacherSettingsChangedPayload,
)
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.session import LeaseStatus, PrefetchStatus, SessionRecord, SessionStatus
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed, make_rng
from envloom.session.base import BatchStatus, TaskBatch, TaskHandle
from envloom.session.context import (
    ContextManifest,
    WorkspaceTeacherContext,
    build_manifest,
    check_manifest_repos,
    spec_of_task,
)
from envloom.session.engine import SessionEngine, delivery_status
from envloom.session.lease import LeaseKeeper, default_holder
from envloom.session.log import (
    SessionLog,
    iter_session_events,
    latest_snapshot,
    session_prefix,
    snapshot_key,
)
from envloom.session.prefetch import BuildResult, Prefetcher
from envloom.session.trajectories import check_trajectory_ref
from envloom.teacher import TeacherFactory, make_teacher
from envloom.workspace.difficulty import WorkspaceUnitInfo

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = [
    "OnlineSession",
    "ReplayReport",
    "SessionConfigInput",
    "SessionTaskSource",
    "open_session",
    "peek_session_status",
    "replay_session",
]

_log = logging.getLogger(__name__)

#: Session settings: a YAML file or a mapping merged over the workspace configuration.
SessionConfigInput = Path | Mapping[str, Any] | None

_ITER_POLL_S = 0.5


# ---------------------------------------------------------------------------------------------
# files of a session
# ---------------------------------------------------------------------------------------------


def _key(session_id: str, name: str) -> str:
    return f"{session_prefix(session_id)}{name}"


def _effective_config(ws: "Workspace", config: SessionConfigInput) -> EnvloomConfig:
    overrides: Mapping[str, Any]
    if config is None:
        overrides = {}
    elif isinstance(config, Path):
        try:
            loaded = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read session config {config}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"session config {config} must contain a mapping")
        overrides = loaded
    else:
        overrides = config
    base = ws.config.model_dump(mode="json")
    try:
        return EnvloomConfig.model_validate(deep_merge(base, dict(overrides)))
    except ValidationError as exc:
        raise ConfigError(f"invalid session configuration:\n{exc}") from exc


def _frozen_config(cfg: EnvloomConfig) -> tuple[bytes, str]:
    body = cfg.model_dump(mode="json", exclude={"workspace"})
    return yaml.safe_dump(body, sort_keys=True).encode("utf-8"), hashlib.sha256(
        canonical_json(body)
    ).hexdigest()


def _find_record(ws: "Workspace", catalog: SessionCatalog, name: str) -> SessionRecord | None:
    record = catalog.find_session(name)
    if record is not None:
        return record
    # The catalog is an index: fall back to storage (e.g. after `envloom catalog rebuild`).
    for key in sorted(ws.storage.list_keys("sessions/")):
        if key.endswith("/session.json") and key.count("/") == 2:
            found = SessionRecord.model_validate_json(ws.storage.read_bytes(key))
            if found.name == name:
                catalog.create_session(found)
                return found
    return None


class _SessionFiles:
    """The write-once files of a session: config, teacher view, prior and identity."""

    def __init__(self, ws: "Workspace", record: SessionRecord) -> None:
        stored = yaml.safe_load(ws.storage.read_bytes(_key(record.session_id, "config.yaml")))
        self.config = EnvloomConfig.model_validate(stored or {})
        self.manifest = ContextManifest.model_validate_json(
            ws.storage.read_bytes(_key(record.session_id, "context.json"))
        )
        prior_key = _key(record.session_id, "global_prior.json")
        self.prior = (
            GlobalPrior.model_validate_json(ws.storage.read_bytes(prior_key))
            if ws.storage.exists(prior_key)
            else None
        )


def _build_engine(
    ws: "Workspace",
    record: SessionRecord,
    files: _SessionFiles,
    teacher: TeacherFactory,
) -> SessionEngine:
    model = IrtModel(
        files.config.difficulty,
        WorkspaceUnitInfo(ws),
        global_prior=files.prior,
        seed=derive_seed(record.seed, "difficulty"),
        auto_refit=True,
    )
    archive: dict[str, VariantSpec] = {}
    for task_id in files.manifest.archive:
        try:
            task = ws.catalog.get_task(task_id)
            spec = spec_of_task(task, ws.catalog.get_units(task.units))
        except NotFoundError:
            spec = None
        if spec is None:
            _log.warning("archive task %s of session %s is gone", task_id, record.session_id)
            continue
        archive[task_id] = spec
    manifest = files.manifest

    def make_context(engine: SessionEngine) -> WorkspaceTeacherContext:
        return WorkspaceTeacherContext(
            ws,
            manifest,
            teacher_config=lambda: engine.teacher_config,
            archive=engine.archive_candidates,
            ready=engine.ready_candidates,
        )

    return SessionEngine(
        ws_context=make_context,
        session_id=record.session_id,
        seed=record.seed,
        config=files.config,
        manifest=manifest,
        model=model,
        teacher_factory=teacher,
        archive_specs=archive,
    )


def _session_catalog(ws: "Workspace") -> SessionCatalog:
    if not isinstance(ws.catalog, SessionCatalog):
        raise ConfigError(
            f"the catalog backend {type(ws.catalog).__name__} does not support sessions "
            "(it must implement envloom.catalog.base.SessionCatalog)"
        )
    return ws.catalog


# ---------------------------------------------------------------------------------------------
# open / replay
# ---------------------------------------------------------------------------------------------


def open_session(
    ws: "Workspace",
    name: str,
    *,
    config: SessionConfigInput = None,
    seed: int | None = None,
    policy_version: str | None = None,
    teacher: TeacherFactory | None = None,
    holder: str | None = None,
    ability_prior: tuple[float, float] | None = None,
    background: bool = True,
) -> "OnlineSession":
    """Create the session ``name`` or resume it (same name ⇒ resume; ``docs/08`` §1).

    Args:
        ws: The workspace.
        name: Session name, unique in the workspace.
        config: Session settings merged over the workspace configuration (``teacher``,
            ``difficulty``, ``session`` keys); frozen into ``sessions/<id>/config.yaml`` on
            creation.
            On resume it must be omitted or give the same effective configuration.
        seed: Session seed (default: derived from the workspace seed and the name). On resume it
            must be omitted or equal the stored seed.
        policy_version: Initial policy version (required on creation). On resume, a different
            version is recorded as an ``advance`` with zero training steps.
        teacher: Factory ``(context, teacher_settings, teacher_seed) -> Teacher`` (default
            :func:`envloom.teacher.make_teacher`, the bandit teacher); pass the same one on
            resume and replay.
        holder: Lease holder ID (default: unique per session object).
        ability_prior: ``(mean, sd)`` of the first policy version's ability on creation, e.g.
            ``ws.calibrated_ability(profile_id).prior()`` (cold start, ``docs/07`` §9); logged in
            the first ``policy_advanced`` event. Ignored on resume.
        background: Keep ``teacher.prefetch.per_repo`` tasks building in the background. Pass
            ``False`` for short-lived control calls (CLI ``pause``/``stop``) that should not start
            builds; selected tasks are still built on demand by ``next_batch``.

    Raises:
        SessionLeaseError: If another writer holds the session.
        ConfigError: If the configuration or seed conflicts with the stored session.
        EnvloomError: If the workspace has nothing to propose from.
    """
    catalog = _session_catalog(ws)
    factory = teacher if teacher is not None else make_teacher
    record = _find_record(ws, catalog, name)
    if record is None:
        if policy_version is None:
            raise SessionError(f"session {name!r} does not exist; pass policy_version= to create")
        record = _create_files(ws, catalog, name, config, seed, policy_version)
        created = True
    else:
        created = False
        files = _SessionFiles(ws, record)
        if config is not None and (
            _frozen_config(_effective_config(ws, config))[1] != record.config_hash
        ):
            raise ConfigError(
                f"session {name!r} was created with another configuration; resume it without "
                "config= (change teacher settings with session.update_settings)"
            )
        if seed is not None and seed != record.seed:
            raise ConfigError(f"session {name!r} has seed {record.seed}, not {seed}")
    files = _SessionFiles(ws, record)
    lease = LeaseKeeper(
        catalog, record.session_id, holder or default_holder(), files.config.session.lease_ttl_s
    )
    try:
        engine = _build_engine(ws, record, files, factory)
        next_seq = 0
        snap = latest_snapshot(ws.storage, record.session_id)
        if snap is not None:
            next_seq = engine.load_snapshot(json.loads(snap[1]))
        replayed = 0
        for event in iter_session_events(ws.storage, record.session_id, start_seq=next_seq):
            engine.apply(event)
            replayed += 1
            next_seq = event.seq + 1
        session = OnlineSession(
            ws,
            record,
            engine,
            SessionLog(ws.storage, record.session_id, next_seq),
            lease,
            background=background,
        )
        catalog.set_session_status(record.session_id, "open")
    except BaseException:
        lease.stop(release=True)
        raise
    try:
        session._start(
            created=created,
            policy_version=policy_version,
            replayed=replayed,
            ability_prior=ability_prior,
        )
    except BaseException:
        session._abort()
        raise
    return session


def _create_files(
    ws: "Workspace",
    catalog: SessionCatalog,
    name: str,
    config: SessionConfigInput,
    seed: int | None,
    policy_version: str,
) -> SessionRecord:
    cfg = _effective_config(ws, config)
    config_bytes, config_hash = _frozen_config(cfg)
    name_scope = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    record = SessionRecord(
        session_id=make_session_id(),
        name=name,
        seed=derive_seed(ws.config.seed, "session", name_scope) if seed is None else seed,
        initial_policy_version=policy_version,
        config_hash=config_hash,
        tool_version=__version__,
        created_at=datetime.now(UTC),
    )
    manifest = build_manifest(ws, lambda: catalog.list_tasks(status="valid"), goal=cfg.goal)
    check_manifest_repos(manifest)
    sid = record.session_id
    # Write-once files first, then the catalog row, which is the commit point (docs/17 §2.1).
    ws.storage.write_bytes(_key(sid, "config.yaml"), config_bytes)
    ws.storage.write_bytes(
        _key(sid, "context.json"), canonical_json(manifest.model_dump(mode="json"))
    )
    if ws.storage.exists(GLOBAL_PRIOR_KEY):
        ws.storage.write_bytes(
            _key(sid, "global_prior.json"), ws.storage.read_bytes(GLOBAL_PRIOR_KEY)
        )
    ws.storage.write_bytes(
        _key(sid, "session.json"), canonical_json(record.model_dump(mode="json"))
    )
    catalog.create_session(record)
    _log.info("created session %s (%s)", name, sid)
    return record


class ReplayReport(Record):
    """Result of :func:`replay_session`."""

    session_id: str
    events: int = Field(ge=0)
    proposals: int = Field(ge=0)
    deliveries: int = Field(ge=0)
    state_digest: str
    """SHA-256 of the replayed model, teacher and session state."""


def replay_session(
    ws: "Workspace",
    name: str,
    *,
    teacher: TeacherFactory | None = None,
    until_seq: int | None = None,
) -> ReplayReport:
    """Rebuild a session's state from its event log and check every recorded decision.

    Starts from the frozen configuration and teacher view (no snapshot), applies every event with
    ``seq < until_seq`` (all if ``None``) and recomputes each ``proposal`` and ``batch_delivered``.
    Read-only: takes no lease and writes nothing (``docs/09`` §6, ``envloom replay``).

    Raises:
        ReplayMismatchError: If a recomputed decision differs from the logged one.
        NotFoundError: If there is no session called ``name``.
    """
    record = _find_record(ws, _session_catalog(ws), name)
    if record is None:
        raise NotFoundError(f"no session named {name!r}")
    factory = teacher if teacher is not None else make_teacher
    engine = _build_engine(ws, record, _SessionFiles(ws, record), factory)
    counts = Counter[str]()
    for event in iter_session_events(ws.storage, record.session_id):
        if until_seq is not None and event.seq >= until_seq:
            break
        engine.apply(event)
        counts[event.type] += 1
    return ReplayReport(
        session_id=record.session_id,
        events=sum(counts.values()),
        proposals=counts["proposal"],
        deliveries=counts["batch_delivered"],
        state_digest=engine.state_digest(),
    )


def _status(
    engine: SessionEngine,
    record: SessionRecord,
    *,
    next_seq: int,
    lease: LeaseStatus,
    pending: int,
) -> SessionStatus:
    ready_by_pair: Counter[str] = Counter()
    for task_id in engine.state.ready.values():
        spec = engine.state.specs[task_id]
        ready_by_pair[f"{spec.repo_id}/{spec.family}"] += 1
    current = engine.state.policy_version or ""
    return SessionStatus(
        session_id=record.session_id,
        name=record.name,
        state=engine.session_state,
        state_reason=engine.state.reason,
        policy_version=current,
        ability=engine.ability(),
        calibration=engine.calibration("all"),
        calibration_current_version=engine.calibration(f"v:{current}"),
        groups=engine.groups_status(),
        coverage=engine.coverage_status(),
        holdout=engine.holdout_status(),
        prefetch=PrefetchStatus(
            pending=pending,
            ready=len(engine.state.ready),
            failed=engine.state.counters["materialize_failed"],
            ready_by_pair=dict(sorted(ready_by_pair.items())),
        ),
        counts=engine.counts_status(),
        budgets=engine.budget_status(),
        next_seq=next_seq,
        last_snapshot_seq=engine.state.last_snapshot_seq,
        lease=lease,
        teacher=engine.teacher_diagnostics(),
    )


def peek_session_status(
    ws: "Workspace", name: str, *, teacher: TeacherFactory | None = None
) -> SessionStatus:
    """A session's status from storage alone, read-only (no lease, nothing written).

    Restores the latest snapshot and applies the log tail, as resume does. ``lease`` reports the
    current holder from the catalog (empty when nobody holds it); ``prefetch.pending`` is 0.

    Raises:
        NotFoundError: If there is no session called ``name``.
    """
    catalog = _session_catalog(ws)
    record = _find_record(ws, catalog, name)
    if record is None:
        raise NotFoundError(f"no session named {name!r}")
    engine = _build_engine(ws, record, _SessionFiles(ws, record), teacher or make_teacher)
    next_seq = 0
    snap = latest_snapshot(ws.storage, record.session_id)
    if snap is not None:
        next_seq = engine.load_snapshot(json.loads(snap[1]))
    for event in iter_session_events(ws.storage, record.session_id, start_seq=next_seq):
        engine.apply(event)
        next_seq = event.seq + 1
    holder, expires = catalog.session_lease(record.session_id)
    return _status(
        engine,
        record,
        next_seq=next_seq,
        lease=LeaseStatus(holder=holder or "", expires_at=expires),
        pending=0,
    )


# ---------------------------------------------------------------------------------------------
# the live session
# ---------------------------------------------------------------------------------------------


class _WorkspaceSinks:
    """Delivers session events to the workspace's sinks, read at delivery time; closes nothing."""

    name = "workspace-sinks"

    def __init__(self, bus: AsyncEventBus) -> None:
        self._bus = bus

    def emit(self, event: Event) -> None:
        for sink in self._bus.sinks:
            try:
                sink.emit(event)
            except Exception:
                _log.exception("event sink %r failed on session event", getattr(sink, "name", sink))

    def close(self) -> None:
        return None


class SessionTaskSource:
    """:class:`~envloom.session.base.TaskSource` of an :class:`OnlineSession`."""

    def __init__(self, session: "OnlineSession") -> None:
        self._session = session

    def next_batch(self, n: int, timeout: float | None = None) -> TaskBatch:
        """Up to ``n`` tasks; see :meth:`OnlineSession.next_batch`."""
        return self._session.next_batch(n, timeout=timeout)

    def __iter__(self) -> Iterator[TaskHandle]:
        """Yield single tasks until the session is stopped or out of budget.

        While paused or when nothing is ready, waits briefly and asks again.
        """
        wait = threading.Event()
        while True:
            batch = self._session.next_batch(1)
            if batch:
                yield batch[0]
                continue
            if batch.status in ("stopped", "exhausted"):
                return
            wait.wait(_ITER_POLL_S)


class OnlineSession:
    """A session attached to a training run; see the module docstring.

    Create with ``Workspace.session(...)`` (:func:`open_session`). Thread-safe: calls are
    serialized. Use as a context manager or call :meth:`close`.
    """

    def __init__(
        self,
        ws: "Workspace",
        record: SessionRecord,
        engine: SessionEngine,
        log: SessionLog,
        lease: LeaseKeeper,
        *,
        background: bool = True,
    ) -> None:
        self._ws = ws
        self._background = background
        self.record = record
        self.engine = engine
        self._log = log
        self._lease = lease
        self._lock = threading.RLock()
        self._committed = log.next_seq
        self._broken: BaseException | None = None
        self._closed = False
        self.prefetcher = Prefetcher(ws)
        self._bus = AsyncEventBus(
            [cast(EventSink, _WorkspaceSinks(ws.events))],
            start_seq=log.next_seq,
            name=f"envloom-session-{record.session_id}",
        )
        engine.model.on_report = self._model_updated

    # ------------------------------------------------------------------ identity
    @property
    def session_id(self) -> str:
        """Session ID (``s-<ULID>``)."""
        return self.record.session_id

    @property
    def name(self) -> str:
        """Session name."""
        return self.record.name

    @property
    def policy_version(self) -> str:
        """Current policy version."""
        version = self.engine.state.policy_version
        assert version is not None
        return version

    @property
    def model(self) -> IrtModel:
        """The session's difficulty model (read it; change it only through the session)."""
        return self.engine.model

    @property
    def teacher_config(self) -> TeacherConfig:
        """Current teacher settings."""
        return self.engine.teacher_config

    @property
    def next_seq(self) -> int:
        """Sequence number of the next event in the session's log."""
        return self._log.next_seq

    def task_source(self) -> SessionTaskSource:
        """The task source for this session."""
        return SessionTaskSource(self)

    # ------------------------------------------------------------------ plumbing
    def _start(
        self,
        *,
        created: bool,
        policy_version: str | None,
        replayed: int,
        ability_prior: tuple[float, float] | None = None,
    ) -> None:
        with self._op():
            self._emit(
                SessionStartedEvent,
                SessionStartedPayload(
                    config_hash=self.record.config_hash,
                    seed=self.record.seed,
                    tool_version=__version__,
                    name=self.record.name,
                    resumed=not created,
                ),
            )
            if created:
                assert policy_version is not None
                metadata: dict[str, JsonValue] = {}
                if ability_prior is not None:
                    metadata["ability_prior"] = [float(ability_prior[0]), float(ability_prior[1])]
                self._emit(
                    PolicyAdvancedEvent,
                    PolicyAdvancedPayload(
                        policy_version=policy_version, train_steps_since_prev=0, metadata=metadata
                    ),
                )
            elif policy_version is not None and policy_version != self.policy_version:
                self._advance(policy_version, 0)
            else:
                _log.info("resumed session %s after replaying %d events", self.name, replayed)
            self._prefetch()

    @contextlib.contextmanager
    def _op(self) -> Iterator[None]:
        with self._lock:
            if self._closed:
                raise SessionError(f"session {self.name!r} is closed")
            if self._broken is not None:
                raise SessionError(
                    f"session {self.name!r} failed mid-operation ({self._broken!r}); reopen it "
                    "with Workspace.session to resume from storage"
                ) from self._broken
            self._lease.check()
            try:
                yield
                self._commit()
            except BaseException as exc:
                if self._log.next_seq > self._committed:
                    self._broken = exc  # state moved past the durable log
                raise

    def _emit(
        self,
        cls: type[Any],
        payload: BaseModel,
        *,
        proposal: Any = None,
    ) -> Event:
        event: Event = self._log.append(new_event(cls, payload))
        self.engine.apply(event, proposal=proposal, verify=False)
        return event

    def _commit(self, *, snapshot: bool = False) -> None:
        for adjustment in self.engine.take_adjustments():
            self._emit(ExplorationAdjustedEvent, adjustment)
        events = self._log.commit()
        self._committed = self._log.next_seq
        for event in events:
            self._bus.publish(event)
        last = self.engine.state.last_snapshot_seq
        since = self._log.next_seq - (last + 1 if last is not None else 0)
        if since > 0 and (snapshot or since >= self.engine.config.session.snapshot_every):
            self._snapshot()

    def _snapshot(self) -> str:
        key = self._log.write_snapshot(self.engine.snapshot_body(self._log.next_seq))
        self._emit(SnapshotEvent, SnapshotPayload(seq=self._log.next_seq, path=key))
        for event in self._log.commit():
            self._bus.publish(event)
        self._committed = self._log.next_seq
        return key

    def _model_updated(self, report: FitReport) -> None:
        # model_updated events are derived (replay recomputes them), so they go to the workspace
        # bus for observers, not into the session's log.
        metrics = {
            **report.metrics,
            "n_observations": float(report.n_observations),
            "duration_s": report.duration_s,
        }
        kind = "online" if report.kind == "online" else "refit"
        event = new_event(
            ModelUpdatedEvent,
            ModelUpdatedPayload(kind=kind, metrics=dict(sorted(metrics.items()))),
        )
        self._ws.events.publish(event.model_copy(update={"session_id": self.session_id}))

    def _ingest(self) -> None:
        for result in self.prefetcher.drain():
            self._record_build(result)

    def _record_build(self, result: BuildResult) -> None:
        spec, task = result.spec, result.task
        if task is not None and task.status == "valid":
            built = spec
            if task.variant_id != spec.variant_id:
                # The family dropped masked units (docs/04 §2): log the spec the task was built
                # from, so the model attributes outcomes to the units actually in the task.
                try:
                    built = spec_of_task(task, self._ws.catalog.get_units(task.units)) or spec
                except NotFoundError:
                    built = spec
            self._emit(
                MaterializedEvent,
                MaterializedPayload(
                    variant_id=spec.variant_id,
                    task_id=task.task_id,
                    gates_summary={g.name: g.passed for g in task.gates},
                    duration_s=result.duration_s,
                    spec=built,
                ),
            )
        else:
            failed = sorted(g.name for g in task.gates if not g.passed) if task else []
            self._emit(
                MaterializeFailedEvent,
                MaterializeFailedPayload(
                    variant_id=spec.variant_id, failed_gates=failed, reason=result.error or ""
                ),
            )

    def _adopt_built(self, spec: VariantSpec) -> bool:
        """Log an already valid catalog task for ``spec`` (built earlier or elsewhere)."""
        if spec.variant_id in self.engine.state.failed:
            return False
        existing = self._ws.catalog.find_task(spec.variant_id)
        if existing is None or existing.status != "valid":
            return False
        self._record_build(BuildResult(spec, existing, None, 0.0))
        return True

    def _build_now(self, spec: VariantSpec) -> None:
        if self._adopt_built(spec) or spec.variant_id in self.engine.state.failed:
            return
        started = datetime.now(UTC)
        task: Task | None = None
        error: str | None = None
        try:
            task = self._ws.materialize(spec)
        except EnvloomError as exc:
            error = str(exc)
        duration = (datetime.now(UTC) - started).total_seconds()
        self._record_build(BuildResult(spec, task, error, max(duration, 0.0)))

    def _prefetch(self) -> None:
        engine = self.engine
        cfg = engine.teacher_config.prefetch
        if not self._background or cfg.per_repo <= 0 or engine.session_state != "active":
            return
        ctx = engine.ctx
        pairs = {(r, f) for r in ctx.training_repos() for f in ctx.families(r)}
        load: Counter[tuple[str, str]] = Counter()
        for task_id in engine.state.ready.values():
            spec = engine.state.specs[task_id]
            load[(spec.repo_id, spec.family)] += 1
        for spec in self.prefetcher.pending():
            load[(spec.repo_id, spec.family)] += 1
        deficit = sum(max(cfg.per_repo - load[p], 0) for p in pairs)
        if deficit <= 0:
            return
        rng = make_rng(engine.seed, "teacher", "prefetch", str(self.next_seq))
        for spec in engine.teacher.prefetch_targets(deficit, engine.model, rng):
            pair = (spec.repo_id, spec.family)
            known = spec.variant_id in engine.state.variant_task
            if pair not in pairs or load[pair] >= cfg.per_repo or known:
                continue
            if spec.variant_id in engine.state.failed or self._adopt_built(spec):
                continue
            if self.prefetcher.submit(spec):
                load[pair] += 1

    def _handle(
        self, task_id: str, *, eval_only: bool, extra: Mapping[str, JsonValue]
    ) -> TaskHandle:
        spec = self.engine.state.specs[task_id]
        ref = f"tasks/{task_id}"
        local_path = getattr(self._ws.storage, "local_path", None)
        path = local_path(ref) if callable(local_path) else self._ws.storage.materialize(ref)
        metadata: dict[str, JsonValue] = {
            "variant_id": spec.variant_id,
            "repo_id": spec.repo_id,
            "family": spec.family,
            "unit_ids": list(spec.unit_ids),
            "policy_version": self.policy_version,
            "session_id": self.session_id,
            **extra,
        }
        return TaskHandle(
            task_id=task_id,
            path=Path(path),
            group_size=self.engine.state.group_size_of.get(
                task_id, self.engine.teacher_config.group_size
            ),
            is_eval_only=eval_only,
            metadata=metadata,
            ref=ref,
        )

    # ------------------------------------------------------------------ trainer API
    def next_batch(self, n: int, timeout: float | None = None) -> TaskBatch:
        """Propose and deliver up to ``n`` tasks (``docs/07``, ``docs/17`` §6 E-09).

        Selected specs that are not built yet are materialized in the background. If one is not
        ready within the wait time (``timeout``; default ``teacher.prefetch.max_wait_s``, ``0``
        for never waiting), the best ready candidate substitutes for it and the original keeps
        building for later proposals.

        Returns:
            A :class:`TaskBatch`; its ``status`` is ``empty`` when nothing was ready (the
            ``batch_delivered`` event says the same), or ``paused``/``stopped``/``exhausted``.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be >= 0")
        with self._op():
            self._ingest()
            engine = self.engine
            state = engine.session_state
            if state != "active":
                return TaskBatch([], status=cast(BatchStatus, state))
            request = engine.request(n)
            proposal, payload = engine.propose(request)
            self._emit(ProposalEvent, payload, proposal=proposal)
            unbuilt = [c.spec for c in proposal.selected if engine.task_of(c) is None]
            waiting = []
            for spec in unbuilt:
                if spec.variant_id in engine.state.failed or self._adopt_built(spec):
                    continue
                self.prefetcher.submit(spec)
                waiting.append(spec.variant_id)
            wait_s = engine.teacher_config.prefetch.max_wait_s if timeout is None else timeout
            if waiting and wait_s > 0:
                self.prefetcher.wait(waiting, wait_s)
                self._ingest()
            items = engine.plan_delivery(proposal)
            status = delivery_status(n, len(items))
            self._emit(
                BatchDeliveredEvent,
                BatchDeliveredPayload(
                    request_id=request.request_id,
                    requested=n,
                    tasks=items,
                    status=cast(Any, status),
                ),
            )
            if status == "empty":
                _log.warning("session %s: no task ready for %s", self.name, request.request_id)
            self._prefetch()
            handles = [self._delivered_handle(item, request.request_id) for item in items]
            return TaskBatch(
                handles, status=cast(BatchStatus, status), request_id=request.request_id
            )

    def _delivered_handle(self, item: DeliveredTask, request_id: str) -> TaskHandle:
        extra: dict[str, JsonValue] = {"request_id": request_id}
        if item.substituted_for is not None:
            extra["substituted_for"] = item.substituted_for
        return self._handle(item.task_id, eval_only=False, extra=extra)

    def report(self, results: Sequence[RolloutResult]) -> None:
        """Record rollout results, possibly from older policy versions (D-19).

        The difficulty model learns first (rollouts with ``infra_error`` are excluded, D-18), then
        the teacher observes. Already reported rollout IDs are ignored. ``trajectory_ref`` must be
        ``None``, an external URI or ``trajectories/<session_id>/<rollout_id>.json`` (E-11).

        Raises:
            NotFoundError: If a result names a task the workspace does not know (nothing is
                recorded then).
            EnvloomError: If a ``trajectory_ref`` breaks the convention.
        """
        results = list(results)
        if not results:
            return
        with self._op():
            self._ingest()
            engine = self.engine
            unknown = []
            for r in results:
                check_trajectory_ref(r.trajectory_ref, self.session_id, r.rollout_id)
                if r.task_id not in engine.state.specs:
                    try:
                        engine.ctx.spec_for_task(r.task_id)
                    except NotFoundError:
                        unknown.append(r.task_id)
            if unknown:
                raise NotFoundError(f"unknown tasks reported: {', '.join(sorted(set(unknown)))}")
            fresh: list[RolloutResult] = []
            duplicates: list[str] = []
            batch_ids: set[str] = set()
            for r in results:
                if r.rollout_id in engine.state.seen_rollouts or r.rollout_id in batch_ids:
                    duplicates.append(r.rollout_id)
                else:
                    batch_ids.add(r.rollout_id)
                    fresh.append(r)
            was_exhausted = engine.state.budget_exhausted
            self._emit(
                RolloutsReportedEvent,
                RolloutsReportedPayload(results=fresh, duplicates=duplicates),
            )
            if fresh:
                self._ws.catalog.add_rollouts(fresh)
            budget = engine.budget_payload()
            if was_exhausted is None and budget is not None:
                self._emit(BudgetExhaustedEvent, budget)
                _log.warning(
                    "session %s: budget %s reached (%s of %s); no more proposals",
                    self.name,
                    budget.budget,
                    budget.used,
                    budget.limit,
                )

    def advance(self, policy_version: str, train_steps: int) -> None:
        """Move to a new checkpoint reached after ``train_steps`` from the current one."""
        if train_steps < 0:
            raise ValueError("train_steps must be >= 0")
        with self._op():
            self._ingest()
            self._advance(policy_version, train_steps)
            self._prefetch()
            self._commit(snapshot=True)

    def _advance(self, policy_version: str, train_steps: int) -> None:
        self._emit(
            PolicyAdvancedEvent,
            PolicyAdvancedPayload(
                policy_version=policy_version,
                train_steps_since_prev=train_steps,
                parent_version=self.engine.state.policy_version,
            ),
        )

    def predict(
        self, task_or_spec: str | VariantSpec, policy_version: str | None = None
    ) -> Prediction:
        """Predicted outcome of a task ID or variant spec (current version if ``None``)."""
        with self._lock:
            spec = (
                self.engine.spec_of(task_or_spec) if isinstance(task_or_spec, str) else task_or_spec
            )
            return self.engine.model.predict(spec, policy_version)

    def siblings(self, task_id: str, move: str) -> list[VariantSpec]:
        """Neighbouring variants of a task in the variant graph (``Family.neighbors``).

        Args:
            task_id: A task known to the session or the catalog.
            move: ``"easier"`` or ``"harder"`` (neighbours predicted easier/harder for the current
                version, closest first), ``"all"``, or a family move name (e.g. ``"hint_level+1"``).
        """
        with self._lock:
            spec = self.engine.spec_of(task_id)
            neighbors = list(get_family(spec.family).neighbors(spec))
            if move == "all":
                return [n.spec for n in neighbors]
            if move not in ("easier", "harder"):
                return [n.spec for n in neighbors if n.move == move]
            base = self.engine.model.predict(spec).p_mean
            scored = []
            for n in neighbors:
                p = self.engine.model.predict(n.spec).p_mean
                if (p > base) if move == "easier" else (p < base):
                    scored.append((abs(p - base), n.spec.variant_id, n.spec))
            return [s for _, _, s in sorted(scored, key=lambda t: (t[0], t[1]))]

    def holdout_tasks(self) -> list[TaskHandle]:
        """Pending eval-only probes on held-out repos, materialized now (``docs/07`` §5).

        Default delivery from spike S2: run them in your evaluation loop (no gradients) and
        report them with ``is_eval_only=True``. Each call returns the probes requested since the
        previous call (logged as ``holdout_probe_requested``).
        """
        with self._op():
            self._ingest()
            engine = self.engine
            pending = list(engine.state.pending_probes)
            if not pending:
                return []
            task_ids: list[str] = []
            for cand in pending:
                if engine.task_of(cand) is None:
                    self._build_now(cand.spec)
                task_id = engine.task_of(cand)
                if task_id is not None and task_id not in task_ids:
                    task_ids.append(task_id)
            self._emit(HoldoutProbeRequestedEvent, HoldoutProbeRequestedPayload(task_ids=task_ids))
            return [
                self._handle(t, eval_only=True, extra={"holdout_probe": True}) for t in task_ids
            ]

    # ------------------------------------------------------------------ control (E-08, E-10)
    def pause(self, reason: str = "") -> None:
        """Stop proposing until :meth:`resume` (``next_batch`` returns ``paused`` batches)."""
        self._set_state("paused", reason)

    def resume(self, reason: str = "") -> None:
        """Propose again after :meth:`pause`.

        Raises:
            SessionError: If the session was stopped.
        """
        self._set_state("active", reason)

    def stop(self, reason: str = "") -> None:
        """Stop proposing for good; late reports are still accepted."""
        self._set_state("stopped", reason)

    def _set_state(self, state: str, reason: str) -> None:
        with self._op():
            current = self.engine.state.lifecycle
            if current == state:
                return
            if current == "stopped":
                raise SessionError(f"session {self.name!r} is stopped")
            self._emit(
                SessionStateChangedEvent,
                SessionStateChangedPayload(state=cast(Any, state), reason=reason),
            )

    def update_settings(self, changes: TeacherConfig | Mapping[str, Any]) -> TeacherConfig:
        """Change teacher settings (band, family mix, group size, ...) as a logged event (E-10).

        ``changes`` is a complete :class:`TeacherConfig` or a partial mapping merged over the
        current settings. Replay applies the change at the same point of the log.

        Raises:
            ConfigError: If the merged settings are invalid.
        """
        with self._op():
            current = self.engine.teacher_config
            if isinstance(changes, TeacherConfig):
                new = changes
            else:
                try:
                    new = TeacherConfig.model_validate(
                        deep_merge(current.model_dump(mode="json"), dict(changes))
                    )
                except ValidationError as exc:
                    raise ConfigError(f"invalid teacher settings:\n{exc}") from exc
            old_json, new_json = current.model_dump(mode="json"), new.model_dump(mode="json")
            changed = sorted(k for k in new_json if new_json[k] != old_json.get(k))
            if changed:
                self._emit(
                    TeacherSettingsChangedEvent,
                    TeacherSettingsChangedPayload(teacher=new_json, changed=changed),
                )
            return self.engine.teacher_config

    # ------------------------------------------------------------------ status and lifecycle
    def status(self) -> SessionStatus:
        """Versioned status JSON (``docs/17`` §6 E-07; ``schemas/session_status.schema.json``)."""
        with self._lock:
            return _status(
                self.engine,
                self.record,
                next_seq=self._log.next_seq,
                lease=LeaseStatus(holder=self._lease.holder, expires_at=self._lease.expires_at),
                pending=len(self.prefetcher.pending()),
            )

    def snapshot(self) -> str:
        """Write a snapshot now; returns its storage key."""
        with self._op():
            self._ingest()
            self._commit()
            last = self.engine.state.last_snapshot_seq
            if last is not None and last == self._log.next_seq - 1:
                return snapshot_key(self.session_id, last)
            return self._snapshot()

    def close(self) -> None:
        """Log what finished building, snapshot, release the lease and stop background work.

        Idempotent. Specs still building are cancelled cooperatively; a resumed session builds
        them again if the teacher still wants them.
        """
        with self._lock:
            if self._closed:
                return
            try:
                if self._broken is None and self._lease.lost is None:
                    with self._op():
                        self._ingest()
                        self._commit(snapshot=True)
            finally:
                self._closed = True
                self.prefetcher.close()
                self._bus.close()
                self._lease.stop(release=True)
                with contextlib.suppress(EnvloomError):
                    _session_catalog(self._ws).set_session_status(self.session_id, "closed")

    def _abort(self) -> None:
        """Release everything without writing (the session failed while opening)."""
        with self._lock:
            self._closed = True
            self.prefetcher.close()
            self._bus.close()
            self._lease.stop(release=True)

    def __enter__(self) -> "OnlineSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"OnlineSession({self.name!r}, {self.session_id})"
