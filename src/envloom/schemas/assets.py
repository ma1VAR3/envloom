"""Onboarding artifacts consumed by task families (``docs/03`` §2, ``docs/01`` §4).

Onboarding writes these under ``repos/<repo_id>/`` in :class:`~envloom.storage.Storage`.
Families read them through ``ctx.repo_asset(repo_id, name)``. ``RepoProfile`` records their keys.
"""

from typing import Final, Literal

from pydantic import Field

from envloom.schemas._base import Record, VersionedRecord
from envloom.schemas.repo import DocSource

__all__ = [
    "ONBOARDING_ARTIFACTS",
    "UNVERSIONED_ARTIFACTS",
    "ArtifactName",
    "CoverageMap",
    "DocPassage",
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
    "base_generated",  # JSON {path: base64}: files the repo base image build wrote under /app
]

#: Storage key of each artifact, relative to ``repos/<repo_id>/``.
ONBOARDING_ARTIFACTS: Final[dict[str, str]] = {
    "function_index": "indices/function_index.json",
    "coverage_map": "indices/coverage_map.json",
    "tests_all": "indices/tests_all.txt",
    "tests_visible": "indices/tests_visible.txt",
    "tests_hidden": "indices/tests_hidden.txt",
    "docs_index": "indices/docs_index.jsonl",
    "base_generated": "base/generated.json",
}

#: Artifacts outside ``RepoProfile.artifact_sha256`` and the repo asset version: they are a
#: function of inputs already in it (``base_generated``: the repo image tag).
UNVERSIONED_ARTIFACTS: Final[frozenset[str]] = frozenset({"base_generated"})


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


class DocPassage(Record):
    """One documentation passage: a line of ``docs_index.jsonl`` (``docs/03`` §2 step 7).

    Offsets are character offsets into the file's UTF-8 text (``end`` exclusive), so
    ``text == file_text[start:end]`` for prose passages. For docstrings, ``text`` is the cleaned
    docstring and the offsets span the string literal.
    """

    passage_id: str = Field(pattern=r"^d-[0-9a-f]{12}$")
    """Stable ID derived from ``(path, start, text)``."""
    source: DocSource
    path: str
    """Path relative to the repository root, POSIX style."""
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    heading: str | None = None
    """Nearest enclosing section heading of prose passages."""
    symbol: str | None = None
    """Qualified name a docstring belongs to (module docstrings: the module path)."""
    text: str
    grounding: bool = True
    """Whether the passage may ground hidden-only units (false for changelogs, D-17)."""
