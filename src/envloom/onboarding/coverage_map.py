"""Step 5 of onboarding: build the test ↔ line map from coverage.py contexts (``docs/03``)."""

from collections.abc import Collection, Mapping

from envloom.schemas.assets import CoverageMap

__all__ = ["build_coverage_map", "line_rate"]


def build_coverage_map(
    repo_id: str, coverage_json: Mapping[str, object], tests: Collection[str]
) -> CoverageMap:
    """Convert ``coverage json --show-contexts`` output into a :class:`CoverageMap`.

    Only contexts naming a test in ``tests`` (the usable, non-flaky tests) are kept, so families
    never pick a killing test that is flaky or broken. Files and lines are sorted.

    Args:
        repo_id: The repository ID recorded in the map.
        coverage_json: Parsed coverage JSON report.
        tests: Node IDs of usable tests.
    """
    files_raw = coverage_json.get("files", {})
    assert isinstance(files_raw, dict)
    used: set[str] = set()
    per_file: dict[str, dict[int, list[str]]] = {}
    for path in sorted(files_raw):
        info = files_raw[path]
        contexts = info.get("contexts", {}) if isinstance(info, dict) else {}
        lines: dict[int, list[str]] = {}
        for line, ctxs in contexts.items():
            names = sorted({c for c in ctxs if c in tests})
            if names:
                lines[int(line)] = names
                used.update(names)
        if lines:
            per_file[path.replace("\\", "/")] = lines
    ordered = sorted(used)
    index = {t: i for i, t in enumerate(ordered)}
    files = {
        path: {str(ln): [index[t] for t in names] for ln, names in sorted(lines.items())}
        for path, lines in per_file.items()
    }
    return CoverageMap(repo_id=repo_id, tests=ordered, files=files)


def line_rate(coverage_json: Mapping[str, object]) -> float:
    """Covered statements over all statements of the measured library files."""
    totals = coverage_json.get("totals", {})
    if not isinstance(totals, dict):
        return 0.0
    statements = int(totals.get("num_statements", 0))
    covered = int(totals.get("covered_lines", 0))
    return covered / statements if statements else 0.0
