"""Shared fixtures: a bugfix asset pool on ``minilib``, built once per test session."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from envloom.families.bugfix import Bugfix
from envloom.families.bugfix.assets import repo_asset_version
from envloom.llm.base import LLMRequest, LLMResponse
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from tests.fakes import MINILIB_REPO_ID, FixtureContext, minilib_context

#: Fast build settings for tests (few candidates per function).
FAST: dict[str, Any] = {
    "assets": {"max_candidates_per_function": 3},
    "allow_ungrounded_hidden": True,
}

DOCS_INDEX = [
    {
        "passage_id": "docs/api.md#stack",
        "source": "docs/api.md",
        "kind": "markdown",
        "text": "`BoundedStack(capacity)` holds at most `capacity` items. `push` raises "
        "`OverflowError` when full and\n`pop` raises `IndexError` when empty. `peek` returns "
        "the top item without removing it.",
    },
    {
        "passage_id": "docs/api.md#mean",
        "source": "docs/api.md",
        "kind": "markdown",
        "text": "`mean(values)` returns the arithmetic mean and raises `ValueError` for an empty "
        "sequence.",
    },
    {"passage_id": "CHANGELOG.md#1", "source": "CHANGELOG.md", "kind": "changelog", "text": "x"},
]


def add_docs_index(ctx: FixtureContext) -> None:
    """Upload a small docs index for minilib (the shared fixture has none)."""
    body = "".join(json.dumps(p) + "\n" for p in DOCS_INDEX)
    ctx.storage.write_bytes(
        f"repos/{MINILIB_REPO_ID}/indices/docs_index.jsonl", body.encode("utf-8")
    )


class FakeLLM:
    """Deterministic fake :class:`~envloom.llm.base.LLMClient` keyed by role."""

    def __init__(self, handlers: Mapping[str, Callable[[LLMRequest], str]]) -> None:
        self.handlers = dict(handlers)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Answer with the handler of ``request.role``."""
        self.requests.append(request)
        text = self.handlers[request.role](request)
        return LLMResponse(text=text, cache_key=f"k{len(self.requests)}", from_cache=False)


@dataclass
class Pool:
    """A built pool and its context."""

    ctx: FixtureContext
    family: Bugfix
    rav: str

    def validated(self, kind: str = "bug") -> list[Unit]:
        return [u for u in self.ctx.catalog.list_units(status="validated") if u.kind == kind]

    def spec(self, units: list[Unit], **knobs: int | bool) -> VariantSpec:
        return VariantSpec.create(
            repo_id=MINILIB_REPO_ID,
            repo_asset_version=self.rav,
            family="bugfix",
            family_version=self.family.version,
            unit_ids=[u.unit_id for u in units],
            knobs=dict(knobs),
        )

    def one_per_function(self, n: int, observability: str | None = None) -> list[Unit]:
        chosen: dict[str, Unit] = {}
        for u in self.validated():
            if observability and u.observability != observability:
                continue
            assert u.locus is not None
            chosen.setdefault(u.locus.qualname, u)
        return list(chosen.values())[:n]


def build_pool(scratch: Path, config: Mapping[str, Any] = FAST) -> Pool:
    ctx = minilib_context(scratch, family="bugfix", family_config=dict(config))
    family = Bugfix()
    family.build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    return Pool(ctx, family, repo_asset_version(ctx.repo(MINILIB_REPO_ID)))


@pytest.fixture(scope="session")
def pool(tmp_path_factory: pytest.TempPathFactory) -> Pool:
    """Pool built with ungrounded hidden units allowed (no LLM)."""
    return build_pool(tmp_path_factory.mktemp("pool"))
