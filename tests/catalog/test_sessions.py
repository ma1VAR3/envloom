"""Session index and single-writer leases in the SQL catalog (``docs/17`` §6 E-05, E-06)."""

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from envloom.catalog import SqlCatalog
from envloom.catalog.base import SessionCatalog
from envloom.errors import NotFoundError, SessionError, SessionLeaseError
from envloom.ids import make_session_id
from envloom.schemas.session import SessionRecord
from tests.catalog.test_contract import make_task


def _record(name: str) -> SessionRecord:
    return SessionRecord(
        session_id=make_session_id(),
        name=name,
        seed=1,
        initial_policy_version="v0",
        config_hash="0" * 64,
        tool_version="0",
        created_at=datetime.now(UTC),
    )


@pytest.fixture(params=["", "ws_a_"])
def catalog(tmp_path: Path, request: pytest.FixtureRequest) -> SqlCatalog:
    cat = SqlCatalog(f"sqlite:///{tmp_path}/c.sqlite", table_prefix=request.param)
    cat.migrate()
    return cat


def test_sessions_are_indexed_by_unique_name(catalog: SqlCatalog) -> None:
    assert isinstance(catalog, SessionCatalog)
    rec = _record("run")
    catalog.create_session(rec)
    assert catalog.find_session("run") == rec
    assert catalog.find_session("other") is None
    with pytest.raises(SessionError, match="already exists"):
        catalog.create_session(_record("run"))
    catalog.create_session(_record("another"))
    assert [r.name for r in catalog.list_sessions()] == ["another", "run"]
    catalog.set_session_status(rec.session_id, "closed")
    with pytest.raises(NotFoundError):
        catalog.set_session_status("s-" + "0" * 26, "closed")


def test_lease_is_exclusive_until_released_or_expired(catalog: SqlCatalog) -> None:
    rec = _record("run")
    catalog.create_session(rec)
    sid = rec.session_id
    expiry = catalog.acquire_session_lease(sid, "a", 0.2)
    assert expiry > datetime.now(UTC)
    assert catalog.acquire_session_lease(sid, "a", 0.2) >= expiry  # re-entrant for the holder
    with pytest.raises(SessionLeaseError, match="held by 'a'"):
        catalog.acquire_session_lease(sid, "b", 0.2)
    catalog.renew_session_lease(sid, "a", 0.2)
    with pytest.raises(SessionLeaseError, match="lost"):
        catalog.renew_session_lease(sid, "b", 0.2)
    holder, until = catalog.session_lease(sid)
    assert holder == "a" and until is not None and until.tzinfo is not None
    catalog.release_session_lease(sid, "b")  # not the holder: no effect
    assert catalog.session_lease(sid)[0] == "a"
    catalog.release_session_lease(sid, "a")
    assert catalog.session_lease(sid) == (None, None)
    catalog.acquire_session_lease(sid, "b", 0.05)
    time.sleep(0.1)
    catalog.acquire_session_lease(sid, "a", 1.0)  # b's lease expired
    with pytest.raises(SessionLeaseError):
        catalog.renew_session_lease(sid, "b", 1.0)
    with pytest.raises(NotFoundError):
        catalog.acquire_session_lease("s-" + "0" * 26, "a", 1.0)


def test_list_tasks_by_status(catalog: SqlCatalog) -> None:
    valid = make_task("t-" + "a" * 16, "vs-" + "b" * 16)
    invalid = valid.model_copy(update={"task_id": "t-" + "f" * 16, "status": "invalid"})
    catalog.upsert_task(invalid)
    catalog.upsert_task(valid)
    assert [t.task_id for t in catalog.list_tasks()] == sorted([valid.task_id, invalid.task_id])
    assert catalog.list_tasks(status="valid") == [valid]
