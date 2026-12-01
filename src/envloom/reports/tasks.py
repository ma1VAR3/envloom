"""Task / materialization report: gate pass rates over materialized tasks (``docs/11`` §1, §5)."""

import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import AwareDatetime, Field

from envloom.reports._markdown import Cell, count_table, fmt_float, fmt_pct, table
from envloom.reports.base import Report
from envloom.schemas._base import Record
from envloom.schemas.task import Task

__all__ = ["GateStats", "TaskGateReport", "task_gate_report"]


class GateStats(Record):
    """Pass statistics of one gate over all tasks that ran it."""

    runs: int = Field(ge=0)
    passed: int = Field(ge=0)
    pass_rate: float
    mean_duration_s: float = Field(ge=0.0)
    max_duration_s: float = Field(ge=0.0)


class TaskGateReport(Report):
    """Gate results over a set of materialized tasks."""

    report_type: Literal["tasks"] = "tasks"
    label: str
    tasks_total: int = Field(ge=0)
    by_status: dict[str, int]
    valid_rate: float | None
    gates: dict[str, GateStats]
    failures_by_gate: dict[str, int]
    """Tasks failing each gate (a task can fail several)."""
    tasks_by_unit_count: dict[int, int]
    invalid_tasks: list[str]

    def to_markdown(self) -> str:
        """Render the report as Markdown."""
        out = [f"# Task gate report: {self.label}\n\n"]
        out.append(
            f"{self.tasks_total} tasks; valid rate {fmt_pct(self.valid_rate)}.\n\n"
            "## Tasks by status\n\n"
        )
        out.append(count_table("Status", self.by_status))
        out.append("\n## Gates\n\n")
        rows: list[list[Cell]] = [
            [
                name,
                g.runs,
                g.passed,
                fmt_pct(g.pass_rate),
                fmt_float(g.mean_duration_s),
                fmt_float(g.max_duration_s),
            ]
            for name, g in sorted(self.gates.items())
        ]
        out.append(table(["Gate", "Runs", "Passed", "Pass rate", "Mean s", "Max s"], rows))
        out.append("\n## Gate failures\n\n")
        out.append(count_table("Gate", self.failures_by_gate))
        out.append("\n## Tasks by number of units\n\n")
        out.append(
            table(
                ["Units", "Tasks"],
                [[n, c] for n, c in sorted(self.tasks_by_unit_count.items())],
            )
        )
        if self.invalid_tasks:
            out.append("\n## Invalid tasks\n\n")
            out.extend(f"- `{t}`\n" for t in self.invalid_tasks)
        out.append(self._footer())
        return "".join(out)


def task_gate_report(
    tasks: Sequence[Task], *, label: str = "all tasks", generated_at: AwareDatetime | None = None
) -> TaskGateReport:
    """Summarize gate results of ``tasks`` (order-independent)."""
    ordered = sorted(tasks, key=lambda t: t.task_id)
    durations: dict[str, list[float]] = {}
    passes: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    for t in ordered:
        for g in t.gates:
            durations.setdefault(g.name, []).append(g.duration_s)
            if g.passed:
                passes[g.name] += 1
            else:
                failures[g.name] += 1
    gates = {
        name: GateStats(
            runs=len(ds),
            passed=passes[name],
            pass_rate=passes[name] / len(ds),
            mean_duration_s=statistics.fmean(ds),
            max_duration_s=max(ds),
        )
        for name, ds in sorted(durations.items())
    }
    by_status = Counter(t.status for t in ordered)
    return TaskGateReport(
        generated_at=generated_at,
        label=label,
        tasks_total=len(ordered),
        by_status=dict(sorted(by_status.items())),
        valid_rate=by_status["valid"] / len(ordered) if ordered else None,
        gates=gates,
        failures_by_gate=dict(sorted(failures.items())),
        tasks_by_unit_count=dict(sorted(Counter(len(t.units) for t in ordered).items())),
        invalid_tasks=[t.task_id for t in ordered if t.status == "invalid"],
    )
