"""Online sessions on synthetic workspaces (``docs/08`` §1, ``docs/09`` §6, ``docs/17`` §6)."""

import json
import time
from pathlib import Path

import pytest

from envloom.errors import (
    ConfigError,
    EnvloomError,
    NotFoundError,
    ReplayMismatchError,
    SessionError,
    SessionLeaseError,
)
from envloom.events import CallbackSink
from envloom.schemas.events import Event
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.session import SessionStatus
from envloom.schemas.trajectory import trajectory_key
from envloom.session import Session, TaskSource
from envloom.session.base import TaskBatch
from envloom.session.log import events_prefix, iter_session_events
from envloom.teacher import BanditTeacher
from envloom.workspace import Workspace
from tests.session.conftest import (
    SYNC,
    WORLD,
    WORLD_HOLDOUT,
    WsFactory,
    open_stub,
    student_for,
    train_steps,
    ws_config,
)
from tests.session.teacher_stub import StubTeacher, adjusting_factory, stub_factory

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"


def _events(ws: Workspace, session_id: str) -> list[Event]:
    return list(iter_session_events(ws.storage, session_id))


def _types(ws: Workspace, session_id: str) -> list[str]:
    return [e.type for e in _events(ws, session_id)]


def _proposal_bytes(ws: Workspace, session_id: str) -> list[str]:
    return [
        e.payload.model_dump_json()
        for e in _events(ws, session_id)
        if e.type in ("proposal", "batch_delivered")
    ]


# --- create, resume, protocol --------------------------------------------------------------------


def test_create_and_resume_by_name(make_ws: WsFactory) -> None:
    ws = make_ws()
    sess = open_stub(ws, config=SYNC)
    typed: Session = sess  # mypy checks the structural match
    source: TaskSource = sess.task_source()
    assert isinstance(typed, Session) and isinstance(source, TaskSource)
    sid = sess.session_id
    student = student_for(ws)
    train_steps(sess, ws, student, 2)
    before = sess.status()
    sess.close()
    sess.close()  # idempotent

    again = open_stub(ws, policy_version=None)
    assert again.session_id == sid
    after = again.status()
    assert after.counts == before.counts
    assert after.policy_version == before.policy_version == "sim-v2"
    started = [e for e in _events(ws, sid) if e.type == "session_started"]
    assert [e.payload.resumed for e in started] == [False, True]
    # The session config was frozen: a different one is refused, the same one accepted.
    again.close()
    with pytest.raises(ConfigError, match="another configuration"):
        open_stub(ws, config={"teacher": {"group_size": 2}})
    with pytest.raises(ConfigError, match="seed"):
        open_stub(ws, seed=999)
    open_stub(ws, config=SYNC).close()


def test_resume_with_a_new_policy_version_advances(make_ws: WsFactory) -> None:
    ws = make_ws()
    open_stub(ws, config=SYNC).close()
    with open_stub(ws, policy_version="restart-1") as sess:
        assert sess.policy_version == "restart-1"
        assert sess.model.versions == ["sim-v0", "restart-1"]


def test_unknown_session_needs_a_policy_version(make_ws: WsFactory) -> None:
    ws = make_ws()
    with pytest.raises(SessionError, match="policy_version"):
        ws.session("nope", teacher=stub_factory)
    with pytest.raises(NotFoundError):
        ws.replay_session("nope", teacher=stub_factory)


def test_default_teacher_is_the_bandit_and_replays(make_ws: WsFactory) -> None:
    ws = make_ws()
    student = student_for(ws)
    with ws.session("x", policy_version="sim-v0", config=SYNC) as sess:
        assert isinstance(sess.engine.teacher, BanditTeacher)
        train_steps(sess, ws, student, 2, batch=3)
        diagnostics = sess.status().teacher
        assert diagnostics is not None and diagnostics["proposals"] == 2
    assert ws.replay_session("x").state_digest == sess.engine.state_digest()


def test_handles_point_at_task_directories(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        batch = sess.task_source().next_batch(3)
        assert isinstance(batch, TaskBatch) and batch.status == "full" and len(batch) == 3
        for h in batch:
            assert h.group_size == 4 and not h.is_eval_only
            assert h.ref == f"tasks/{h.task_id}"
            assert (h.path / "task.toml").is_file()
            assert h.metadata["session_id"] == sess.session_id
            assert ws.catalog.get_task(h.task_id).status == "valid"


# --- event log, snapshots, replay ----------------------------------------------------------------


def test_replay_reproduces_every_decision(make_ws: WsFactory) -> None:
    ws = make_ws()
    # Background prefetch on: readiness depends on timing, but the log records it.
    cfg = {"teacher": {"prefetch": {"per_repo": 2}, "group_size": 4}}
    sess = open_stub(ws, config=cfg)
    train_steps(sess, ws, student_for(ws), 6, timeout=0.2)
    sess.update_settings({"band": [0.1, 0.9]})
    sess.task_source().next_batch(2, timeout=0)
    sess.close()
    report = ws.replay_session("run", teacher=stub_factory)
    assert report.proposals == 7 and report.deliveries == 7
    assert report.state_digest == sess.engine.state_digest()
    partial = ws.replay_session("run", teacher=stub_factory, until_seq=10)
    assert partial.events == 10


def test_replay_detects_a_tampered_decision(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        train_steps(sess, ws, student_for(ws), 2)
        sid = sess.session_id
    keys = sorted(ws.storage.list_keys(events_prefix(sid)))
    for key in keys:
        lines = ws.storage.read_bytes(key).splitlines()
        for i, line in enumerate(lines):
            data = json.loads(line)
            if data["type"] == "proposal":
                data["payload"]["selected"] = list(reversed(data["payload"]["selected"]))[:1]
                lines[i] = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
                ws.storage.delete(key)
                ws.storage.write_bytes(key, b"\n".join(lines) + b"\n")
                with pytest.raises(ReplayMismatchError, match="proposal"):
                    ws.replay_session("run", teacher=stub_factory)
                return
    pytest.fail("no proposal logged")


def test_identical_runs_log_identical_decisions(make_ws: WsFactory) -> None:
    logs = []
    for name in ("a", "b"):
        ws = make_ws(name)
        with open_stub(ws, config=SYNC, seed=5) as sess:
            train_steps(sess, ws, student_for(ws), 4)
            logs.append(_proposal_bytes(ws, sess.session_id))
    assert logs[0] == logs[1] and len(logs[0]) == 8


def test_snapshots_are_write_once_and_cover_the_log(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {**SYNC, "session": {"snapshot_every": 5}}
    with open_stub(ws, config=cfg) as sess:
        train_steps(sess, ws, student_for(ws), 3)
        key = sess.snapshot()
        assert sess.snapshot() == key  # nothing happened since
        sid = sess.session_id
    snaps = sorted(ws.storage.list_keys(f"sessions/{sid}/snapshots/"))
    assert len(snaps) >= 4
    body = json.loads(ws.storage.read_bytes(snaps[-1]))
    assert set(body) == {"format", "session_id", "next_seq", "core", "model", "teacher"}
    events = _events(ws, sid)
    snapshot_events = [e for e in events if e.type == "snapshot"]
    assert [e.payload.path for e in snapshot_events] == snaps
    assert all(e.session_id == sid for e in events)


def test_kill_and_resume_from_storage_continues_identically(make_ws: WsFactory) -> None:
    """E-05: a process dies mid-run; another resumes from storage and decides the same."""
    cfg = {**SYNC, "session": {"lease_ttl_s": 0.3, "snapshot_every": 7}}
    ref_ws = make_ws("ref")
    with open_stub(ref_ws, config=cfg, seed=9) as ref:
        train_steps(ref, ref_ws, student_for(ref_ws), 6)
        expected = _proposal_bytes(ref_ws, ref.session_id)

    ws = make_ws("crash")
    sess = open_stub(ws, config=cfg, seed=9)
    student = student_for(ws)
    train_steps(sess, ws, student, 3)
    sess.task_source().next_batch(4)  # committed, then the process "dies" before reporting
    sess._lease.stop(release=False)  # no close, no release: the heartbeat simply stops
    sess.prefetcher.close()

    other = Workspace.open(ws.location, overrides=ws_config(Path(ws.location).parent))
    try:
        with pytest.raises(SessionLeaseError, match="held by"):
            open_stub(other)
        time.sleep(0.4)  # the dead owner's lease expires
        resumed = open_stub(other, policy_version=None)
        assert resumed.session_id == sess.session_id
        assert resumed.status().counts.proposals == 4
        # The trainer restarts the interrupted step: it asks again and continues.
        student2 = student_for(other)
        for _ in range(3):
            student2.advance()
        train_steps(resumed, other, student2, 3)
        resumed.close()
        got = _proposal_bytes(other, sess.session_id)
    finally:
        other.close()
    # Steps 1-3 match exactly; step 4 was proposed twice (before and after the crash).
    assert got[:6] == expected[:6]
    assert len(got) == 2 * 7


def test_lease_conflict_and_release(make_ws: WsFactory) -> None:
    ws = make_ws()
    first = open_stub(ws, config=SYNC)
    with pytest.raises(SessionLeaseError, match="held by"):
        open_stub(ws)
    first.close()
    second = open_stub(ws)
    assert second.status().lease is not None
    second.close()


def test_lost_lease_fences_the_writer(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {**SYNC, "session": {"lease_ttl_s": 0.15}}
    sess = open_stub(ws, config=cfg)
    sess._lease.stop(release=False)  # heartbeat dies, lease expires
    time.sleep(0.2)
    thief = open_stub(ws)
    sess._lease._lost = "taken over"  # what the next heartbeat would find
    with pytest.raises(SessionLeaseError):
        sess.task_source().next_batch(1)
    sess.close()  # closing a fenced session must not write
    thief.close()


# --- control: pause, stop, budgets, settings -----------------------------------------------------


def test_pause_resume_stop(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        source = sess.task_source()
        handles = source.next_batch(2)
        sess.pause("operator")
        paused = source.next_batch(2)
        assert paused == [] and paused.status == "paused"
        assert sess.status().state == "paused"
        student = student_for(ws)
        sess.report(student.run([ws.catalog.get_task(h.task_id) for h in handles], 4))
        sess.resume()
        assert source.next_batch(1).status == "full"
        sess.stop("done")
        assert source.next_batch(1).status == "stopped"
        assert list(source) == []  # the iterator ends when the session stops
        with pytest.raises(SessionError, match="stopped"):
            sess.resume()
        states = [
            e.payload.state
            for e in _events(ws, sess.session_id)
            if e.type == "session_state_changed"
        ]
        assert states == ["paused", "active", "stopped"]


def test_rollout_budget_stops_proposals(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {**SYNC, "session": {"budgets": {"max_rollouts": 20}}}
    seen: list[Event] = []
    ws.subscribe(seen.append)
    with open_stub(ws, config=cfg) as sess:
        train_steps(sess, ws, student_for(ws), 2)  # 2 x 4 tasks x 4 rollouts = 32
        batch = sess.task_source().next_batch(4)
        assert batch.status == "exhausted" and batch == []
        status = sess.status()
        assert status.state == "exhausted" and status.budgets.exhausted == "max_rollouts"
        budget = [e for e in _events(ws, sess.session_id) if e.type == "budget_exhausted"]
        assert len(budget) == 1 and budget[0].payload.used == 16 + 16
    ws.events.flush()
    assert any(e.type == "budget_exhausted" and e.session_id == sess.session_id for e in seen)


def test_cost_budget(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {**SYNC, "session": {"budgets": {"max_cost_usd": 1.0}}}
    with open_stub(ws, config=cfg) as sess:
        (h,) = sess.task_source().next_batch(1)
        res = student_for(ws).rollouts(ws.catalog.get_task(h.task_id), 2)
        sess.report(
            [
                r.model_copy(update={"usage": r.usage.model_copy(update={"cost_usd": 0.6})})
                for r in res
            ]
        )
        assert sess.status().budgets.exhausted == "max_cost_usd"
        assert sess.status().counts.cost_usd == pytest.approx(1.2)


def test_settings_change_is_logged_and_replayed(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        train_steps(sess, ws, student_for(ws), 1)
        new = sess.update_settings({"group_size": 2, "band": [0.05, 0.95]})
        assert new.group_size == 2 and new.band == (0.05, 0.95)
        assert sess.update_settings({"group_size": 2}) == new  # no change, no event
        assert isinstance(sess.engine.teacher, StubTeacher)
        assert sess.engine.teacher.config.group_size == 2
        assert all(h.group_size == 2 for h in sess.task_source().next_batch(3))
        with pytest.raises(ConfigError):
            sess.update_settings({"group_size": 0})
        changes = [e for e in _events(ws, sess.session_id) if e.type == "teacher_settings_changed"]
        assert len(changes) == 1
        assert changes[0].payload.changed == ["band", "group_size"]
    ws.replay_session("run", teacher=stub_factory)
    with open_stub(ws) as again:  # resumed sessions keep the changed settings
        assert again.teacher_config.group_size == 2


# --- non-blocking batches and prefetch (E-09) ----------------------------------------------------


def test_non_blocking_batch_signals_an_empty_buffer_then_substitutes(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {"teacher": {"prefetch": {"per_repo": 0}, "group_size": 4}}
    with open_stub(ws, config=cfg) as sess:
        source = sess.task_source()
        empty = source.next_batch(3, timeout=0)  # nothing is built yet and nobody waits
        assert empty == [] and empty.status == "empty"
        delivered = [e for e in _events(ws, sess.session_id) if e.type == "batch_delivered"]
        assert delivered[-1].payload.status == "empty"
        sess.prefetcher.wait([s.variant_id for s in sess.prefetcher.pending()], 30)
        batch = source.next_batch(3, timeout=0)
        assert len(batch) == 3
        # The teacher picked some unbuilt specs again; ready tasks stood in for them.
        subs = [h for h in batch if "substituted_for" in h.metadata]
        assert subs, "expected substitutions for specs that were not ready"
        assert sess.status().counts.substitutions == len(subs)
        # The teacher was told what was delivered instead (from the logged batch_delivered).
        teacher = sess.engine.teacher
        assert isinstance(teacher, StubTeacher)
        assert [p[1] for p in teacher.substitutions] == [h.metadata["variant_id"] for h in subs]
    assert ws.replay_session("run", teacher=stub_factory).state_digest == sess.engine.state_digest()


def test_prefetch_fills_the_buffer_in_the_background(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {"teacher": {"prefetch": {"per_repo": 2}}}
    with open_stub(ws, config=cfg) as sess:
        sess.prefetcher.wait([s.variant_id for s in sess.prefetcher.pending()], 30)
        sess.snapshot()  # ingests finished builds
        status = sess.status()
        assert status.prefetch.ready == 6  # 3 repos x 1 family x 2
        assert set(status.prefetch.ready_by_pair.values()) == {2}
        ready_ids = set(sess.engine.state.ready.values())
        batch = sess.task_source().next_batch(6, timeout=0)
        assert len(batch) == 6
        assert ready_ids & {h.task_id for h in batch}


# --- reports -------------------------------------------------------------------------------------


def test_reports_from_older_policy_versions(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        student = student_for(ws)
        handles = sess.task_source().next_batch(2)
        tasks = [ws.catalog.get_task(h.task_id) for h in handles]
        old = student.run(tasks, 4)  # produced by sim-v0
        sess.advance(student.advance(), train_steps=10)
        sess.advance(student.advance(), train_steps=10)
        sess.report(old)  # arrives late, after two advances
        sess.report(student.run(tasks, 4))
        state = sess.engine.state
        assert state.rollouts_by_version == {"sim-v0": 8, "sim-v2": 8}
        assert sess.model.versions == ["sim-v0", "sim-v1", "sim-v2"]
        assert sess.model.current_version == "sim-v2"
        assert sess.status().calibration_current_version.n == 8


def test_infra_errors_are_excluded_from_learning(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        (h,) = sess.task_source().next_batch(1)
        task = ws.catalog.get_task(h.task_id)
        broken = [
            RolloutResult(
                task_id=h.task_id,
                policy_version="sim-v0",
                rollout_id=f"infra-{i}",
                units=[RolloutUnit(unit_id=u, outcome="error") for u in task.units],
                infra_error=True,
                infra_error_kind="sandbox_lost",
                reward=0.0,
            )
            for i in range(3)
        ]
        n_obs = sess.model.n_unit_observations
        sess.report(broken)
        assert sess.model.n_unit_observations == n_obs
        teacher = sess.engine.teacher
        assert isinstance(teacher, StubTeacher) and teacher.observed == 0
        counts = sess.status().counts
        assert (counts.rollouts, counts.infra_errors, counts.learning_rollouts) == (3, 3, 0)
        sess.report(student_for(ws).rollouts(task, 2))
        assert teacher.observed == 2 and sess.model.n_unit_observations > n_obs


def test_duplicates_unknown_tasks_and_trajectory_refs(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        (h,) = sess.task_source().next_batch(1)
        results = student_for(ws).rollouts(ws.catalog.get_task(h.task_id), 2)
        sess.report(results)
        sess.report(results)  # retried by the trainer
        assert sess.status().counts.rollouts == 2 and sess.status().counts.duplicates == 2
        with pytest.raises(NotFoundError, match="t-00000000000000ff"):
            sess.report([results[0].model_copy(update={"task_id": "t-00000000000000ff"})])
        bad = results[0].model_copy(update={"rollout_id": "x1", "trajectory_ref": "elsewhere.json"})
        with pytest.raises(EnvloomError, match="trajectory_ref"):
            sess.report([bad])
        good = [
            results[0].model_copy(
                update={
                    "rollout_id": "x2",
                    "trajectory_ref": trajectory_key(sess.session_id, "x2"),
                    "signals": {"tests_modified": True, "suspicious_writes": 2},
                }
            ),
            results[1].model_copy(
                update={"rollout_id": "x3", "trajectory_ref": "s3://bucket/traj/x3.json"}
            ),
        ]
        sess.report(good)
        assert sess.status().counts.rollouts == 4
        reported = [e for e in _events(ws, sess.session_id) if e.type == "rollouts_reported"]
        last = reported[-1].payload.results
        assert last[0].signals == {"suspicious_writes": 2, "tests_modified": True}  # E-12
        assert last[1].trajectory_ref == "s3://bucket/traj/x3.json"  # passed through
        assert {r.rollout_id for r in ws.catalog.list_rollouts(task_id=h.task_id)} >= {"x2", "x3"}


def test_predict_and_siblings(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        (h,) = sess.task_source().next_batch(1)
        pred = sess.predict(h.task_id)
        assert 0 <= pred.p_mean <= 1
        spec = sess.engine.spec_of(h.task_id)
        assert sess.predict(spec, "sim-v0") == pred
        everything = sess.siblings(h.task_id, "all")
        assert everything and all(s.unit_ids == spec.unit_ids for s in everything)
        easier = sess.siblings(h.task_id, "easier")
        harder = sess.siblings(h.task_id, "harder")
        assert all(sess.predict(s).p_mean > pred.p_mean for s in easier)
        assert all(sess.predict(s).p_mean < pred.p_mean for s in harder)
        assert len(sess.siblings(h.task_id, "decoys+1")) == 1


# --- holdout probes ------------------------------------------------------------------------------


def test_holdout_probes_are_delivered_eval_only(make_ws: WsFactory) -> None:
    ws = make_ws(world=WORLD_HOLDOUT)
    holdout = ws.catalog.list_repos(status="accepted")[-1].repo_id
    ws.set_holdout([holdout])
    with open_stub(ws, config=SYNC) as sess:
        student = student_for(ws)
        train_steps(sess, ws, student, 3)  # the stub requests probes every 3rd proposal
        assert sess.status().holdout.probes_pending >= 1
        probes = sess.holdout_tasks()
        assert probes and all(p.is_eval_only for p in probes)
        assert all(p.metadata["repo_id"] == holdout for p in probes)
        assert sess.holdout_tasks() == []  # each probe is handed out once
        results = student.run(
            [ws.catalog.get_task(p.task_id) for p in probes], 4, is_eval_only=True
        )
        sess.report(results)
        status = sess.status().holdout
        assert status.holdout.n == len(results) and status.gap is not None
        # Training deliveries never include the holdout repo.
        delivered = {
            sess.engine.state.specs[t].repo_id
            for e in _events(ws, sess.session_id)
            if e.type == "batch_delivered"
            for t in [d.task_id for d in e.payload.tasks]
        }
        assert holdout not in delivered
    ws.replay_session("run", teacher=stub_factory)


# --- status, multi-session, events ---------------------------------------------------------------


def test_status_is_valid_against_the_published_schema(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws, config=SYNC) as sess:
        train_steps(sess, ws, student_for(ws), 3)
        status = sess.status()
    data = json.loads(status.model_dump_json())
    assert SessionStatus.model_validate(data) == status
    schema = json.loads((SCHEMA_DIR / "session_status.schema.json").read_text())
    assert schema == SessionStatus.model_json_schema()
    assert set(schema["required"]) <= set(data)
    assert status.groups.completed == 12 and status.groups.zero_variance_share is not None
    assert status.ability.ci90[0] < status.ability.mean < status.ability.ci90[1]
    assert status.coverage.training_repos == 3


def test_two_sessions_in_two_workspaces_in_one_process(make_ws: WsFactory) -> None:
    ws_a, ws_b = make_ws("a"), make_ws("b", world=WORLD_HOLDOUT)
    seen_a: list[Event] = []
    ws_a.subscribe(seen_a.append)
    a = open_stub(ws_a, "shared-name", config=SYNC)
    b = open_stub(ws_b, "shared-name", config=SYNC)
    a2 = open_stub(ws_a, "second", config=SYNC)  # and two sessions in one workspace
    try:
        sa, sb = student_for(ws_a), student_for(ws_b)
        for _ in range(2):
            train_steps(a, ws_a, sa, 1)
            train_steps(b, ws_b, sb, 1)
            a2.task_source().next_batch(1)
        assert len({a.session_id, b.session_id, a2.session_id}) == 3
        assert a.status().counts.rollouts == b.status().counts.rollouts == 32
        assert not set(a.engine.state.specs) & set(b.engine.state.specs)
    finally:
        for s in (a, b, a2):
            s.close()
    ws_a.events.flush()
    sessions = {e.session_id for e in seen_a if e.session_id}
    assert sessions == {a.session_id, a2.session_id}  # ws_b's events stay in ws_b
    for s, ws in ((a, ws_a), (b, ws_b), (a2, ws_a)):
        # Logged events keep the log's own sequence numbers; model_updated events are derived
        # (not logged) and numbered by the workspace bus.
        seqs = [e.seq for e in seen_a if e.session_id == s.session_id and e.type != "model_updated"]
        if ws is ws_a:
            assert seqs == list(range(len(seqs)))
        ws.replay_session(s.name, teacher=stub_factory)


def test_events_reach_configured_sinks_with_log_sequence(tmp_path: Path) -> None:
    from envloom.sim import create_synthetic_workspace

    sink = CallbackSink()
    got: list[Event] = []
    sink.subscribe(got.append)
    ws = create_synthetic_workspace(
        tmp_path / "ws", WORLD, config=ws_config(tmp_path), sinks=[sink]
    )
    with ws, open_stub(ws, config=SYNC) as sess:
        sess.task_source().next_batch(2)
        sess.close()
        ws.events.flush()
        logged = _events(ws, sess.session_id)
        mine = [e for e in got if e.session_id == sess.session_id and e.type != "model_updated"]
        assert [e.model_dump() for e in mine] == [e.model_dump() for e in logged]


def test_e2e_simulated_student_trains_for_hundreds_of_rollouts(make_ws: WsFactory) -> None:
    ws = make_ws()
    cfg = {"teacher": {"prefetch": {"per_repo": 2, "max_wait_s": 5.0}, "group_size": 8}}
    with open_stub(ws, config=cfg) as sess:
        student = student_for(ws, seed=21)
        results = train_steps(sess, ws, student, 10, batch=4)
        assert len(results) >= 300
        status = sess.status()
        assert status.counts.rollouts == len(results)
        assert status.counts.policy_versions == 11
        assert status.groups.completed == len(results) // 8
        assert 0.0 <= (status.groups.zero_variance_share or 0.0) <= 1.0
        assert status.calibration.n == len(results)
        assert status.coverage.repos_used >= 2
    report = ws.replay_session("run", teacher=stub_factory)
    assert report.state_digest == sess.engine.state_digest()


# --- integration hooks (coordinator contract) ----------------------------------------------------


def test_eval_only_results_feed_the_teacher_but_not_the_model(make_ws: WsFactory) -> None:
    ws = make_ws(world=WORLD_HOLDOUT)
    holdout = ws.catalog.list_repos(status="accepted")[-1].repo_id
    ws.set_holdout([holdout])
    with open_stub(ws, config=SYNC) as sess:
        student = student_for(ws)
        train_steps(sess, ws, student, 3)
        probes = sess.holdout_tasks()
        assert probes
        # Materialized probe tasks are visible to the teacher through the archive.
        archived = {c.task_id for c in sess.engine.archive_candidates()}
        assert {p.task_id for p in probes} <= archived
        teacher = sess.engine.teacher
        assert isinstance(teacher, StubTeacher)
        n_obs, observed = sess.model.n_unit_observations, teacher.observed
        results = student.run(
            [ws.catalog.get_task(p.task_id) for p in probes], 2, is_eval_only=True
        )
        sess.report(results)
        assert sess.model.n_unit_observations == n_obs
        assert teacher.observed == observed + len(results)
    ws.replay_session("run", teacher=stub_factory)


def test_teacher_adjustments_are_logged_and_diagnostics_reach_status(make_ws: WsFactory) -> None:
    ws = make_ws()
    with ws.session("run", teacher=adjusting_factory, policy_version="sim-v0", config=SYNC) as sess:
        train_steps(sess, ws, student_for(ws), 2)
        status = sess.status()
        assert status.teacher is not None and status.teacher["observed"] == 2 * 4 * 4
        sid = sess.session_id
    adjusted = [e for e in _events(ws, sid) if e.type == "exploration_adjusted"]
    assert [e.payload.new_weights["novelty"] for e in adjusted] == [16.0, 32.0]
    ws.replay_session("run", teacher=adjusting_factory)
    with ws.session("run", teacher=adjusting_factory, config=SYNC) as sess:
        train_steps(sess, ws, student_for(ws), 1)
    assert len([e for e in _events(ws, sid) if e.type == "exploration_adjusted"]) == 3
    with open_stub(ws, "plain", config=SYNC) as sess:
        assert sess.status().teacher is None
