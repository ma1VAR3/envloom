"""Steps 4-5 of onboarding: run the test suite in the sandbox and analyze the runs (``docs/03``).

A *suite run* copies the tree plus envloom's runner script into a fresh sandbox container, runs
pytest there (optionally under coverage.py with per-test contexts) and parses the result files.
:func:`analyze_runs` turns repeated runs into the inventory: stable passes, flaky tests (tests that
ever fail on clean code), consistently failing tests and skipped tests.
"""

import json
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Literal

from envloom.sandbox.base import ExecRequest, ImageRef, SandboxBackend
from envloom.schemas._base import InfraErrorKind

__all__ = ["RunSetup", "SuiteInventory", "SuiteRun", "analyze_runs", "run_suite"]

Outcome = Literal["passed", "failed", "skipped"]

_SCRIPTS = ("run_tests.py", "envloom_pytest_plugin.py")
_OUT = ".envloom/out"


@dataclass(frozen=True, slots=True)
class RunSetup:
    """How to run a repository's suite in its image."""

    install: Literal["editable", "pythonpath"]
    import_root: str
    source_pkgs: tuple[str, ...]
    per_test_timeout_s: float = 120.0
    env: tuple[tuple[str, str], ...] = ()
    cpus: int = 2
    memory_mb: int = 4096


@dataclass(slots=True)
class SuiteRun:
    """Parsed result of one suite run."""

    collected: list[str]
    outcomes: dict[str, Outcome]
    durations: dict[str, float]
    collection_errors: list[str]
    exit_code: int | None
    wall_s: float
    timed_out: bool = False
    infra_error: InfraErrorKind | None = None
    installed: bool = False
    no_addopts: bool = False
    coverage_json: dict[str, object] | None = None
    log_tail: str = ""

    @property
    def ok(self) -> bool:
        """Whether the run produced usable per-test results."""
        return self.infra_error is None and bool(self.outcomes)


def _script_text(name: str) -> bytes:
    return resources.files("envloom.onboarding.container").joinpath(name).read_bytes()


def run_suite(
    sandbox: SandboxBackend,
    image: ImageRef,
    tree: Path,
    setup: RunSetup,
    *,
    coverage: bool = False,
    paths: Sequence[str] = (),
    timeout_s: float = 1800.0,
    no_addopts: bool = False,
) -> SuiteRun:
    """Run the suite of ``tree`` once in a fresh container and parse the results."""
    with tempfile.TemporaryDirectory(prefix="envloom-suite-") as tmp:
        work = Path(tmp) / "work"
        shutil.copytree(tree, work, symlinks=True)
        tools = work / ".envloom"
        tools.mkdir(exist_ok=True)
        for name in _SCRIPTS:
            (tools / name).write_bytes(_script_text(name))
        command = [
            "python",
            ".envloom/run_tests.py",
            "--out",
            _OUT,
            "--install",
            setup.install,
            "--import-root",
            setup.import_root,
            "--source-pkgs",
            ",".join(setup.source_pkgs),
            "--per-test-timeout",
            f"{setup.per_test_timeout_s:g}",
        ]
        if coverage:
            command.append("--coverage")
        if no_addopts:
            command.append("--no-addopts")
        command += list(paths)
        out_dir = Path(tmp) / "out"
        env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", **dict(setup.env)}
        result = sandbox.exec(
            ExecRequest(
                image=image,
                command=command,
                workdir=work,
                collect=[_OUT],
                out_dir=out_dir,
                env=env,
                timeout_s=timeout_s,
                cpus=setup.cpus,
                memory_mb=setup.memory_mb,
            )
        )
        return _parse(
            out_dir / _OUT,
            result.exit_code,
            result.timed_out,
            result.infra_error,
            result.duration_s,
            result.stdout + result.stderr,
        )


def _parse(
    out: Path,
    exit_code: int | None,
    timed_out: bool,
    infra_error: InfraErrorKind | None,
    duration: float,
    output: str,
) -> SuiteRun:
    collected: list[str] = []
    if (out / "collected.json").is_file():
        collected = list(json.loads((out / "collected.json").read_text(encoding="utf-8")))
    outcomes: dict[str, Outcome] = {}
    durations: dict[str, float] = {}
    errors: list[str] = []
    session_wall: float | None = None
    pytest_exit: int | None = None
    if (out / "results.jsonl").is_file():
        for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves a partial last line
            if rec.get("kind") == "test":
                outcomes[rec["nodeid"]] = rec["outcome"]
                durations[rec["nodeid"]] = float(rec["duration"])
            elif rec.get("kind") == "collect_error":
                errors.append(rec["nodeid"])
            elif rec.get("kind") == "session":
                session_wall = float(rec["wall_s"])
                pytest_exit = int(rec["exitstatus"])
    summary: dict[str, object] = {}
    if (out / "run.json").is_file():
        summary = json.loads((out / "run.json").read_text(encoding="utf-8"))
    cov = None
    if (out / "coverage.json").is_file():
        cov = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    log_tail = ""
    if (out / "pytest.log").is_file():
        log_tail = "\n".join(
            (out / "pytest.log").read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )
    if not log_tail:
        log_tail = "\n".join(output.splitlines()[-40:])
    if infra_error is None and not timed_out and not summary:
        infra_error = "missing_output"
    raw_code = summary.get("exit_code")
    code = raw_code if isinstance(raw_code, int) else pytest_exit
    if code is None and not timed_out:
        code = exit_code
    return SuiteRun(
        collected=collected,
        outcomes=outcomes,
        durations=durations,
        collection_errors=sorted(set(errors)),
        exit_code=code,
        wall_s=session_wall if session_wall is not None else duration,
        timed_out=timed_out,
        infra_error=infra_error,
        installed=bool(summary.get("installed", False)),
        no_addopts=bool(summary.get("no_addopts", False)),
        coverage_json=cov,
        log_tail=log_tail,
    )


@dataclass(slots=True)
class SuiteInventory:
    """Results of repeated clean-code runs (``docs/03`` §2 step 4)."""

    collected: list[str]
    passing: list[str]
    """Tests that passed in every run (the usable tests)."""
    flaky: list[str]
    """Tests that both passed and failed across runs."""
    failing: list[str]
    """Tests that never passed (environment-dependent, network, broken): excluded."""
    skipped: list[str]
    """Tests skipped (or xfailed) in every run: excluded."""
    runtime_s: float
    durations: dict[str, float] = field(default_factory=dict)

    @property
    def clean_pass_rate(self) -> float:
        """Stable passes over all non-flaky, non-skipped tests."""
        denom = len(self.passing) + len(self.failing)
        return len(self.passing) / denom if denom else 0.0

    @property
    def flaky_fraction(self) -> float:
        """Flaky tests over collected tests."""
        return len(self.flaky) / len(self.collected) if self.collected else 0.0


def analyze_runs(runs: Sequence[SuiteRun]) -> SuiteInventory:
    """Combine repeated runs into an inventory.

    A test missing from a run (e.g. a run cut short by a timeout) counts as not passing in it.
    """
    usable = [r for r in runs if r.outcomes]
    collected = sorted({t for r in usable for t in (r.collected or r.outcomes)})
    passing, flaky, failing, skipped = [], [], [], []
    for test in collected:
        seen = [r.outcomes.get(test) for r in usable]
        if all(o == "skipped" for o in seen):
            skipped.append(test)
        elif all(o == "passed" for o in seen):
            passing.append(test)
        elif any(o == "passed" for o in seen):
            flaky.append(test)
        elif any(o == "skipped" for o in seen) and not any(o == "failed" for o in seen):
            skipped.append(test)  # skipped in some runs and missing in others
        else:
            failing.append(test)
    walls = sorted(r.wall_s for r in usable if not r.timed_out and r.coverage_json is None)
    if not walls:
        walls = sorted(r.wall_s for r in usable)
    runtime = walls[len(walls) // 2] if walls else 0.0
    # Fastest observed duration: the coverage run is slower than plain runs.
    durations: dict[str, float] = {}
    for r in usable:
        for test, d in r.durations.items():
            durations[test] = min(durations.get(test, d), d)
    return SuiteInventory(
        collected=collected,
        passing=passing,
        flaky=flaky,
        failing=failing,
        skipped=skipped,
        runtime_s=runtime,
        durations=durations,
    )
