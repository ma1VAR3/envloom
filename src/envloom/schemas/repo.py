"""Repository onboarding schemas (``docs/02`` §4.1, ``docs/03``)."""

from typing import Literal

from pydantic import AwareDatetime, Field

from envloom.schemas._base import Probability, Record, VersionedRecord

__all__ = [
    "CoverageInfo",
    "DocsInfo",
    "EnvInfo",
    "Feasibility",
    "FeasibilityCheck",
    "ForkInfo",
    "FunctionIndexInfo",
    "LicenseInfo",
    "PythonEnv",
    "RepoProfile",
    "RepoStatus",
    "SizeInfo",
    "SourceRef",
    "TestInventory",
    "TestSplit",
]

RepoStatus = Literal["onboarded", "accepted", "rejected", "failed"]
DocSource = Literal["sphinx", "mkdocs", "markdown", "readme", "docstrings", "other"]


class SourceRef(Record):
    """Pinned source of a repository."""

    url: str
    ref: str
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    retrieved_at: AwareDatetime


class LicenseInfo(Record):
    """Detected license of a repository."""

    spdx: str
    files: list[str]
    permissive: bool
    notes: str = ""


class PythonEnv(Record):
    """Python version and the pinned dependency set of the repository environment."""

    version: str
    requires: list[str]


class ForkInfo(Record):
    """Renamed fork namespace (D-24)."""

    namespace: str
    rename_map: dict[str, str]


class EnvInfo(Record):
    """Container environment of the repository."""

    base_image_digest: str
    dockerfile_sha256: str
    network: Literal["none", "allowlist"] = "none"


class TestInventory(Record):
    """Test suite inventory and flakiness results."""

    __test__ = False  # not a pytest test class

    runner: Literal["pytest"] = "pytest"
    total: int = Field(ge=0)
    collected_ids_file: str
    runtime_s: float = Field(ge=0.0)
    flaky: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    clean_pass_rate: Probability


class TestSplit(Record):
    """Visible/hidden test split; one per repo version (``docs/03`` §2 step 9)."""

    __test__ = False

    visible_file: str
    hidden_file: str
    seed: int = Field(ge=0)
    ratio: Probability


class CoverageInfo(Record):
    """Coverage map summary."""

    db: str
    line_rate: Probability
    per_test_contexts: bool


class DocsInfo(Record):
    """Documentation index summary."""

    index_file: str
    passages: int = Field(ge=0)
    sources: list[DocSource]
    api_doc_coverage: Probability


class FunctionIndexInfo(Record):
    """Function index summary."""

    index_file: str
    count: int = Field(ge=0)
    public: int = Field(ge=0)


class SizeInfo(Record):
    """Repository size."""

    loc: int = Field(ge=0)
    files: int = Field(ge=0)
    modules: int = Field(ge=0)


class FeasibilityCheck(Record):
    """Result of one feasibility check (``docs/03`` §3)."""

    name: str
    passed: bool
    value: float | int | str | bool | None = None
    threshold: float | int | str | bool | None = None
    hard: bool = True
    note: str = ""


class Feasibility(Record):
    """Overall feasibility of a repository."""

    score: Probability
    checks: list[FeasibilityCheck]
    recommendation: Literal["accept", "review", "reject"]


class RepoProfile(VersionedRecord):
    """Result of onboarding one repository at a pinned version."""

    repo_id: str = Field(pattern=r"^r-[a-z0-9-]+-[0-9a-f]{8}$")
    name: str
    source: SourceRef
    license: LicenseInfo
    python: PythonEnv
    fork: ForkInfo
    env: EnvInfo
    tests: TestInventory
    split: TestSplit
    coverage: CoverageInfo
    docs: DocsInfo
    functions: FunctionIndexInfo
    size: SizeInfo
    feasibility: Feasibility
    visibility: Literal["public", "private"] = "public"
    """Private repos default to no fork renaming and report-only license checks (docs/17 §3)."""
    status: RepoStatus = "onboarded"
    holdout: bool = False
    timings: dict[str, float] = Field(default_factory=dict)
    tool_version: str
