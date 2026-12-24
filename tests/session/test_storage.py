"""Sessions on an object store without rename (E-05, E-22) and the log format."""

import uuid
from pathlib import Path

import pytest

from envloom.errors import SessionError
from envloom.events.bus import new_event
from envloom.schemas.events import NoteEvent, NotePayload
from envloom.session.log import SessionLog, iter_session_events, latest_snapshot
from envloom.sim import create_synthetic_workspace
from envloom.storage import FsspecStorage, WorkingSetCache
from envloom.workspace import Workspace
from tests.fakes import MemoryStorage
from tests.session.conftest import SYNC, WORLD, open_stub, student_for, train_steps
from tests.session.teacher_stub import stub_factory
from tests.storage.no_rename_fs import NoRenameFileSystem


def test_session_on_a_store_without_rename(tmp_path: Path) -> None:
    """Log segments, snapshots and session files are whole-object puts to write-once keys."""
    fs = NoRenameFileSystem()
    before = len(fs.attempts)
    location = f"norename://ws-{uuid.uuid4().hex}"
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10**8)
    config = {
        "resources": {"local_cache_dir": str(tmp_path / "cache")},
        "backends": {"catalog": {"url": f"sqlite:///{tmp_path}/catalog.sqlite"}, "sinks": []},
    }
    storage = FsspecStorage(location, fs=fs, local_cache=cache)
    cfg = {**SYNC, "session": {"lease_ttl_s": 0.2, "snapshot_every": 6}}
    with create_synthetic_workspace(location, WORLD, config=config, storage=storage) as ws:
        sess = open_stub(ws, config=cfg)
        train_steps(sess, ws, student_for(ws), 3)
        assert all(h.path.is_dir() for h in sess.task_source().next_batch(2))  # local copies
        sid = sess.session_id
        sess._lease.stop(release=False)  # the owner dies without closing
        sess.prefetcher.close()
    reopened = FsspecStorage(location, fs=fs, local_cache=cache)
    with Workspace.open(location, overrides=config, storage=reopened) as again:
        import time

        time.sleep(0.25)
        with open_stub(again, policy_version=None) as resumed:
            assert resumed.session_id == sid
            assert resumed.status().counts.proposals == 4
            train_steps(resumed, again, student_for(again), 1)
        report = again.replay_session("run", teacher=stub_factory)
        assert report.state_digest == resumed.engine.state_digest()
    assert fs.attempts[before:] == []


def test_log_segments_are_contiguous_and_write_once() -> None:
    storage = MemoryStorage()
    log = SessionLog(storage, "s-X", 0)
    for i in range(3):
        log.append(new_event(NoteEvent, NotePayload(text=str(i))))
    assert [e.seq for e in log.commit()] == [0, 1, 2]
    assert log.commit() == []
    log.append(new_event(NoteEvent, NotePayload(text="3")))
    log.commit()
    events = list(iter_session_events(storage, "s-X"))
    assert [e.seq for e in events] == [0, 1, 2, 3]
    assert all(e.session_id == "s-X" for e in events)
    assert [e.seq for e in iter_session_events(storage, "s-X", start_seq=2)] == [2, 3]
    # A second writer starting from a stale position cannot overwrite a segment.
    stale = SessionLog(storage, "s-X", 3)
    stale.append(new_event(NoteEvent, NotePayload(text="x")))
    with pytest.raises(SessionError, match="another writer"):
        stale.commit()
    # A missing segment is a gap.
    storage.delete("sessions/s-X/events/000000000003.jsonl")
    storage.write_bytes("sessions/s-X/events/000000000004.jsonl", b"")
    with pytest.raises(SessionError, match="gap"):
        list(iter_session_events(storage, "s-X"))
    assert latest_snapshot(storage, "s-X") is None
    key = log.write_snapshot({"x": 1})
    assert log.write_snapshot({"x": 2}) == key  # write-once
    assert latest_snapshot(storage, "s-X") == (4, b'{"x":1}')
