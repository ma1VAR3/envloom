"""The curated registry of pre-vetted public repositories (``docs/17`` §3, D-31).

The registry ships with envloom as ``curated.yaml``. Each entry is pinned to a commit SHA, so
``curated:<name>`` refs are reproducible. Curated repositories are public by definition.
"""

from importlib import resources
from typing import Literal

import yaml
from pydantic import Field

from envloom.errors import NotFoundError
from envloom.onboarding.sources import RepoRef
from envloom.schemas._base import Record, VersionedRecord

__all__ = ["CuratedRegistry", "CuratedRepo", "get_curated", "list_curated", "load_registry"]


class CuratedRepo(Record):
    """One curated repository."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    url: str
    ref: str
    """Upstream tag the commit belongs to."""
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: str
    expected: Literal["accept", "review", "reject", "unverified"] = "unverified"
    notes: str = ""

    def to_ref(self) -> RepoRef:
        """The git reference pinned to this entry's commit."""
        return RepoRef("git", self.url, self.commit, name=self.name)


class CuratedRegistry(VersionedRecord):
    """The registry file."""

    repos: list[CuratedRepo]


def load_registry() -> CuratedRegistry:
    """Load the packaged registry."""
    text = resources.files("envloom.onboarding").joinpath("curated.yaml").read_text("utf-8")
    return CuratedRegistry.model_validate(yaml.safe_load(text))


def list_curated() -> list[CuratedRepo]:
    """All curated repositories, sorted by name."""
    return sorted(load_registry().repos, key=lambda r: r.name)


def get_curated(name: str) -> CuratedRepo:
    """Resolve a curated repository by name.

    Raises:
        NotFoundError: If no entry has this name.
    """
    for repo in load_registry().repos:
        if repo.name == name:
            return repo
    known = ", ".join(r.name for r in list_curated())
    raise NotFoundError(f"no curated repository named {name!r}; known: {known}")
