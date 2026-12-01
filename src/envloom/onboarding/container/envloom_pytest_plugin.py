"""pytest plugin loaded with ``-p envloom_pytest_plugin`` inside the sandbox.

Records the collected node IDs and one JSON line per finished test (outcome and duration), switches
the coverage.py dynamic context to the running test's node ID, and enforces a per-test timeout
with ``SIGALRM`` so one hanging test cannot consume the whole run.
"""

import json
import os
import signal
import threading
import time
from collections.abc import Generator
from pathlib import Path
from types import FrameType
from typing import IO, Any

import pytest

_RESULTS = os.environ.get("ENVLOOM_RESULTS", "")
_COLLECTED = os.environ.get("ENVLOOM_COLLECTED", "")
_TIMEOUT = float(os.environ.get("ENVLOOM_TEST_TIMEOUT", "0") or 0)

_state: dict[str, dict[str, Any]] = {}
_handle: list[IO[str]] = []
_session_start: list[float] = []


def _write(line: dict[str, Any]) -> None:
    if not _RESULTS:
        return
    if not _handle:
        _handle.append(Path(_RESULTS).open("a", encoding="utf-8"))  # noqa: SIM115 - kept open
    _handle[0].write(json.dumps(line, sort_keys=True) + "\n")
    _handle[0].flush()


def _coverage() -> Any:
    try:
        import coverage
    except ImportError:
        return None
    return coverage.Coverage.current()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Remember the start time."""
    _session_start.append(time.monotonic())


def pytest_collection_finish(session: pytest.Session) -> None:
    """Write the collected node IDs."""
    if _COLLECTED:
        with Path(_COLLECTED).open("w", encoding="utf-8") as fh:
            json.dump([item.nodeid for item in session.items], fh)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """Record collection errors (a module that fails to import)."""
    if report.failed:
        _write({"kind": "collect_error", "nodeid": report.nodeid})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Generator[None]:
    """Attribute coverage to the running test (coverage.py dynamic context = node ID)."""
    cov = _coverage()
    if cov is not None:
        cov.switch_context(item.nodeid)
    yield
    if cov is not None:
        cov.switch_context("")


def _on_alarm(signum: int, frame: FrameType | None) -> None:
    raise TimeoutError(f"envloom per-test timeout of {_TIMEOUT:g}s exceeded")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    """Fail a test that runs longer than ``ENVLOOM_TEST_TIMEOUT`` seconds."""
    armed = (
        _TIMEOUT > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    previous: Any = None
    if armed:
        previous = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, _TIMEOUT)
    try:
        yield
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Fold setup/call/teardown reports into one outcome per test."""
    entry = _state.setdefault(report.nodeid, {"outcome": "passed", "duration": 0.0})
    entry["duration"] += float(report.duration)
    if report.failed:
        entry["outcome"] = "failed"
    elif report.skipped and entry["outcome"] != "failed":
        entry["outcome"] = "skipped"
    if report.when == "teardown":
        _write({"kind": "test", "nodeid": report.nodeid, **_state.pop(report.nodeid)})


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write the session summary."""
    wall = time.monotonic() - _session_start[0] if _session_start else 0.0
    _write({"kind": "session", "exitstatus": int(exitstatus), "wall_s": wall})
    for fh in _handle:
        fh.close()
    _handle.clear()
