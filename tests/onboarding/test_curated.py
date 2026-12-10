"""Tests for the curated registry (docs/17 §3)."""

import subprocess

import pytest

from envloom.errors import NotFoundError
from envloom.onboarding import get_curated, list_curated, parse_ref
from envloom.onboarding.pipeline import _resolve


def test_registry_has_at_least_ten_pinned_repos() -> None:
    repos = list_curated()
    assert len(repos) >= 10
    assert [r.name for r in repos] == sorted(r.name for r in repos)
    assert len({r.name for r in repos}) == len(repos)
    assert {"pyparsing", "markdown", "dateutil", "marshmallow", "jinja"} <= {r.name for r in repos}


def test_resolve_by_name() -> None:
    repo = get_curated("attrs")
    ref = repo.to_ref()
    assert ref.kind == "git" and ref.ref == repo.commit and ref.name == "attrs"
    resolved, vis = _resolve(parse_ref("curated:attrs"), None)
    assert resolved == ref and vis == "public"
    with pytest.raises(NotFoundError, match="known"):
        get_curated("nope")


@pytest.mark.network
@pytest.mark.parametrize("name", [r.name for r in list_curated()])
def test_curated_refs_exist(name: str) -> None:
    repo = get_curated(name)
    out = subprocess.run(
        ["git", "ls-remote", repo.url, f"refs/tags/{repo.ref}", f"refs/tags/{repo.ref}^{{}}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout.split()
    assert repo.commit in out, f"{name}: tag {repo.ref} does not point at {repo.commit}"
