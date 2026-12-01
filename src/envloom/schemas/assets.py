"""Onboarding artifacts consumed by task families (``docs/03`` §2, ``docs/01`` §4).

Onboarding writes these under ``repos/<repo_id>/`` in :class:`~envloom.storage.Storage`.
Families read them through ``ctx.repo_asset(repo_id, name)``. ``RepoProfile`` records their keys.
"""

from typing import Final, Literal

from pydantic import Field

from envloom.schemas._base import Record, VersionedRecord

__all__ = [
    "ONBOARDING_ARTIFACTS",
    "ArtifactName",
    "CoverageMap",
    "FunctionIndex",
    "FunctionRecord",
]

ArtifactName = Literal[
    "function_index",  # FunctionIndex JSON
    "coverage_map",  # CoverageMap JSON
    "tests_all",  # newline-separated pytest node IDs (sorted, flaky excluded)
    "tests_visible",  # newline-separated node IDs shipped to agents
    "tests_hidden",  # newline-separated node IDs only the verifier runs
    "docs_index",  # JSONL of doc passages (docs/03 §2)
]

#: Storage key of each artifact, relative to ``repos/<repo_id>/``.
ONBOARDING_ARTIFACTS: Final[dict[str, str]] = {
    "function_index": "indices/function_index.json",
    "coverage_map": "indices/coverage_map.json",
    "tests_all": "indices/tests_all.txt",
    "tests_visible": "indices/tests_visible.txt",
    "tests_hidden": "indices/tests_hidden.txt",
    "docs_index": "indices/docs_index.jsonl",
}


class FunctionRecord(Record):
    """One function or method of the (renamed) fork."""

    file: str
    """Path relative to the repository root, POSIX style."""
    qualname: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    statements: int = Field(ge=0)
    complexity: int = Field(ge=1)
    """Cyclomatic complexity."""
    public: bool
    has_docstring: bool
    is_method: bool = False
    is_property: bool = False
    is_dunder: bool = False
    call_sites: int = Field(default=0, ge=0)
    """Static call sites of the name elsewhere in the repository (approximate)."""
    internal_apis: int = Field(default=0, ge=0)
    """Distinct repository-internal names the body references."""


class FunctionIndex(VersionedRecord):
    """All functions of a repository, sorted by ``(file, line_start)``."""

    repo_id: str
    functions: list[FunctionRecord]


class CoverageMap(VersionedRecord):
    """Which tests execute which lines (``coverage.py`` dynamic contexts, ``docs/03`` §2).

    ``files[file][line]`` lists indices into ``tests``. Line keys are strings (JSON objects).
    """

    repo_id: str
    tests: list[str]
    files: dict[str, dict[str, list[int]]]

    def tests_for_lines(self, file: str, lines: range) -> list[str]:
        """Sorted node IDs of tests that execute any of ``lines`` in ``file``."""
        by_line = self.files.get(file, {})
        idx = {i for ln in lines for i in by_line.get(str(ln), [])}
        return sorted(self.tests[i] for i in idx)
