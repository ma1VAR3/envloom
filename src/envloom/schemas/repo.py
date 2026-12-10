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
    """Container environment of the repository.

    Two images (``docs/03`` §2 step 3): the **env image** holds dependencies only and runs
    onboarding's own test runs; the **repo base image** (``repo_image_*``) is ``FROM`` the env image
    plus the clean renamed fork at ``/app`` with visible tests only. Task images and verifiers
    start from the repo base image.
    """

    base_image_digest: str
    """Digest of the pinned Python base image the env image starts from."""
    dockerfile_sha256: str
    """SHA-256 of the env image Dockerfile (``repos/<id>/env/Dockerfile``)."""
    network: Literal["none", "allowlist"] = "none"
    env_image_tag: str | None = None
    """Content-addressed tag of the env image (``envloom-<sha12>``)."""
    repo_image_tag: str | None = None
    """Content-addressed tag of the repo base image."""
    repo_image_digest: str | None = None
    """Image ID or registry digest of the repo base image on the machine that built it."""
    repo_dockerfile_sha256: str | None = None
    """SHA-256 of the repo base image Dockerfile (``repos/<id>/base/Dockerfile``)."""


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
    artifact_sha256: dict[str, str] = Field(default_factory=dict)
    """SHA-256 of each onboarding artifact (``ONBOARDING_ARTIFACTS`` names except
    ``UNVERSIONED_ARTIFACTS``); part of the repo asset version
    (``envloom.onboarding.repo_asset_version``)."""
