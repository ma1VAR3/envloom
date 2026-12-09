import pytest

from envloom.reports import task_gate_report
from tests.reports.data import tasks
from tests.reports.golden import assert_golden


def test_gate_stats() -> None:
    r = task_gate_report(tasks(), label="minilib bugfix")
    assert r.tasks_total == 4
    assert r.by_status == {"invalid": 1, "valid": 3}
    assert r.valid_rate == pytest.approx(0.75)
    assert r.gates["nop"].pass_rate == 1.0
    assert r.gates["oracle"].runs == 4
    assert r.gates["oracle"].passed == 3
    assert r.gates["leak_scan"].pass_rate == pytest.approx(0.5)
    assert r.failures_by_gate == {"leak_scan": 1, "oracle": 1}
    assert r.tasks_by_unit_count == {1: 1, 3: 2, 6: 1}
    assert r.invalid_tasks == ["t-0000000000000004"]
    assert_golden("tasks.md", r.to_markdown())


def test_empty() -> None:
    r = task_gate_report([])
    assert r.valid_rate is None
    assert r.gates == {}
    assert "0 tasks" in r.to_markdown()
