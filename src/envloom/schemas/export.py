"""Declarative export specs (``docs/08`` §6, D-13)."""

from typing import Literal

from pydantic import Field

from envloom.schemas._base import Probability, Record, VersionedRecord

__all__ = [
    "DifficultyFilter",
    "ExportInclude",
    "ExportQuotas",
    "ExportSelect",
    "ExportSpec",
    "ExportSplits",
    "IncludeExclude",
]


class IncludeExclude(Record):
    """Explicit include/exclude lists; empty ``include`` means "all"."""

    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)


class DifficultyFilter(Record):
    """Keep tasks whose predicted pass rate for ``profile`` falls in ``p_band``."""

    profile: str
    p_band: tuple[Probability, Probability]
    min_obs: int = Field(default=0, ge=0)


class ExportSelect(Record):
    """Which tasks are eligible."""

    status: Literal["valid", "invalid", "retired", "any"] = "valid"
    families: list[str] = Field(default_factory=list)
    repos: IncludeExclude = Field(default_factory=IncludeExclude)
    tasks: IncludeExclude = Field(default_factory=IncludeExclude)
    difficulty: DifficultyFilter | None = None


class ExportQuotas(Record):
    """Limits on how many tasks come from each repo or family."""

    per_repo_max: int | None = Field(default=None, ge=1)
    per_family: dict[str, Probability] = Field(default_factory=dict)


class ExportSplits(Record):
    """How tasks are assigned to train/val/test."""

    by: Literal["repo", "task"] = "repo"
    val: Probability = 0.1
    test: Probability = 0.2
    holdout_repos_to: Literal["test", "val", "exclude"] = "test"


class ExportInclude(Record):
    """Optional packet contents."""

    model_snapshot: bool = True
    sampler_state: bool = True
    trajectories: bool = False


ExportFormat = Literal["harbor_dir", "hf_dataset"]


def _default_formats() -> list[ExportFormat]:
    return ["harbor_dir"]


class ExportSpec(VersionedRecord):
    """An export spec file: filters, quotas, splits and seed, producing a lockfile and packet."""

    name: str = Field(min_length=1)
    seed: int = Field(default=0, ge=0)
    select: ExportSelect = Field(default_factory=ExportSelect)
    quotas: ExportQuotas = Field(default_factory=ExportQuotas)
    splits: ExportSplits = Field(default_factory=ExportSplits)
    include: ExportInclude = Field(default_factory=ExportInclude)
    formats: list[ExportFormat] = Field(default_factory=_default_formats)
