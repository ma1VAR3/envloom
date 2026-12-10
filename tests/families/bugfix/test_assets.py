"""Asset building on minilib: unit gates, records, resumability, grounding and naturalization."""

import json
from pathlib import Path
from typing import Any

from envloom.families.bugfix import Bugfix
from envloom.families.bugfix.assets import repo_asset_version
from envloom.llm.base import LLMRequest
from envloom.materialize.verifier_kit import text_fingerprint
from envloom.mutation import apply_mutant
from envloom.mutation.base import Mutant
from tests.fakes import MINILIB_REPO_ID, minilib_context
from tests.families.bugfix.conftest import FAST, FakeLLM, Pool, add_docs_index, build_pool


def test_pool_has_visible_hidden_and_decoy_units(pool: Pool) -> None:
    bugs = pool.validated()
    assert len(bugs) >= 15
    assert {u.observability for u in bugs} == {"visible", "hidden"}
    assert pool.validated("decoy")
    ops = {u.evidence["op"] for u in bugs}
    assert len(ops) >= 6
    rejected = pool.ctx.catalog.list_units(status="rejected")
    assert all(u.rejection_reasons for u in rejected)


def test_unit_records_are_consistent(pool: Pool) -> None:
    clean_root = pool.ctx.repo_dir(MINILIB_REPO_ID)
    for unit in pool.validated():
        ev = unit.evidence
        assert unit.repo_asset_version == pool.rav
        assert unit.locus is not None
        assert unit.exclusivity_keys == [f"fn:{unit.locus.file}::{unit.locus.qualname}"]
        killing = ev["killing_tests"]
        assert isinstance(killing, dict)
        visible, hidden = killing["visible"], killing["hidden"]
        assert isinstance(visible, list) and isinstance(hidden, list)
        assert visible or hidden
        assert unit.observability == ("visible" if visible else "hidden")
        assert unit.features["n_killing_visible"] == len(visible)
        assert unit.features["naturalized"] is False
        mutant = Mutant.model_validate(ev["mutant"])
        clean = (clean_root / mutant.file).read_text()
        edit = ev["edit"]
        assert isinstance(edit, dict)
        assert str(edit["shipped"]) in apply_mutant(clean, mutant)
        assert ev["clean_function_ast_hash"] == text_fingerprint(str(edit["clean"]))
        assert str(ev["fix_patch"]).startswith(f"--- a/{mutant.file}")


def test_per_function_quota(pool: Pool) -> None:
    per_fn: dict[str, int] = {}
    for u in pool.validated():
        assert u.locus is not None
        per_fn[u.locus.qualname] = per_fn.get(u.locus.qualname, 0) + 1
    assert max(per_fn.values()) <= 3


def test_build_is_resumable_and_deterministic(tmp_path: Path, pool: Pool) -> None:
    family = Bugfix()
    summary = family.build_assets(pool.ctx.repo(MINILIB_REPO_ID), pool.ctx)
    assert summary.units_validated == len(pool.validated()) + len(pool.validated("decoy"))
    again = build_pool(tmp_path / "again")
    assert sorted(u.unit_id for u in again.ctx.catalog.list_units()) == sorted(
        u.unit_id for u in pool.ctx.catalog.list_units()
    )


def test_hidden_units_rejected_at_tier0(tmp_path: Path) -> None:
    cfg = {"assets": {"max_candidates_per_function": 2, "qualnames": ["BoundedStack.push"]}}
    built = build_pool(tmp_path, cfg)
    stack_units = built.ctx.catalog.list_units()
    assert stack_units
    assert not [u for u in stack_units if u.status == "validated" and u.kind == "bug"]
    assert any("ungrounded_hidden" in u.rejection_reasons for u in stack_units)


def _judge(request: LLMRequest) -> str:
    quote = "`push` raises `OverflowError` when full"
    return json.dumps({"verdict": "contradicts", "passage_id": "docs/api.md#stack", "quote": quote})


def test_grounding_with_two_judges(tmp_path: Path) -> None:
    llm = FakeLLM({"grounding_judge": _judge, "naturalize": lambda r: "no code"})
    cfg: dict[str, Any] = {
        "assets": {"max_candidates_per_function": 2, "qualnames": ["BoundedStack.push"]},
        "naturalize": {"enabled": True, "keep_raw_on_fail": True},
    }
    ctx = minilib_context(tmp_path, family="bugfix", family_config=cfg, llm=llm)
    add_docs_index(ctx)
    Bugfix().build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    units = ctx.catalog.list_units(status="validated")
    bugs = [u for u in units if u.kind == "bug"]
    assert bugs
    for u in bugs:
        g = u.evidence["grounding"]
        assert isinstance(g, dict) and g["verified"] is True
        assert g["passage_id"] == "docs/api.md#stack"
        assert u.features["grounded"] is True
        assert u.provenance.llm_calls
    roles = {r.role for r in llm.requests}
    assert roles == {"grounding_judge", "naturalize"}
    judges = [r for r in llm.requests if r.role == "grounding_judge"]
    assert {r.model for r in judges} == {"anthropic/claude-haiku-5.5", "qwen/qwen3.8-27b"}
    assert all(r.tier == 1 and r.family == "bugfix" for r in llm.requests)


def test_grounding_rejects_disagreement_and_non_verbatim(tmp_path: Path) -> None:
    answers = iter(
        [
            {"verdict": "contradicts", "passage_id": "docs/api.md#stack", "quote": "made up"},
            {"verdict": "contradicts", "passage_id": "docs/api.md#stack", "quote": "made up"},
        ]
        * 10
    )
    llm = FakeLLM({"grounding_judge": lambda r: json.dumps(next(answers))})
    cfg: dict[str, Any] = {
        "assets": {"max_candidates_per_function": 1, "qualnames": ["BoundedStack.push"]},
        "naturalize": {"enabled": False},
    }
    ctx = minilib_context(tmp_path, family="bugfix", family_config=cfg, llm=llm)
    add_docs_index(ctx)
    Bugfix().build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    bugs = [u for u in ctx.catalog.list_units() if u.kind == "bug"]
    assert bugs and all(u.status == "rejected" for u in bugs)
    assert any(r.startswith("grounding_failed") for u in bugs for r in u.rejection_reasons)


def _naturalize_identity(request: LLMRequest) -> str:
    """Return the changed function unchanged except for formatting (equivalent)."""
    text = request.messages[-1].content
    changed = text.split("Changed version (keep EXACTLY this behavior):\n```python\n", 1)[1]
    code = changed.split("```", 1)[0]
    return f"```python\n{code}```"


def test_naturalization_accepted_when_equivalent(tmp_path: Path) -> None:
    llm = FakeLLM({"naturalize": _naturalize_identity})
    cfg: dict[str, Any] = {
        **FAST,
        "assets": {"max_candidates_per_function": 2, "qualnames": ["clamp"], "decoys": False},
    }
    ctx = minilib_context(tmp_path, family="bugfix", family_config=cfg, llm=llm)
    Bugfix().build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    bugs = ctx.catalog.list_units(status="validated")
    assert bugs and all(u.evidence["naturalized"] is True for u in bugs)
    eq = bugs[0].evidence["equivalence"]
    assert isinstance(eq, dict) and eq["passed"] is True


def test_naturalization_rejected_when_not_equivalent(tmp_path: Path) -> None:
    def clean_version(request: LLMRequest) -> str:
        text = request.messages[-1].content
        original = text.split("Original version:\n```python\n", 1)[1].split("```", 1)[0]
        # Behaves like the clean code: fails a different test set than the mutant.
        return f"```python\n{original.replace('raise ValueError', 'raise  ValueError')}```"

    llm = FakeLLM({"naturalize": clean_version})
    cfg: dict[str, Any] = {
        **FAST,
        "assets": {"max_candidates_per_function": 2, "qualnames": ["clamp"], "decoys": False},
    }
    ctx = minilib_context(tmp_path, family="bugfix", family_config=cfg, llm=llm)
    Bugfix().build_assets(ctx.repo(MINILIB_REPO_ID), ctx)
    units = ctx.catalog.list_units()
    assert units and not [u for u in units if u.status == "validated"]
    assert any(r.startswith("naturalize_rejected") for u in units for r in u.rejection_reasons)


def test_repo_asset_version_ignores_status() -> None:
    from tests.fakes import minilib_profile

    a = minilib_profile()
    b = minilib_profile(status="onboarded", holdout=True)
    assert repo_asset_version(a) == repo_asset_version(b)
    assert repo_asset_version(a).startswith("ra-")


def test_looping_mutant_rejected_by_derived_build_timeout(tmp_path: Path) -> None:
    # One ``is_prime`` mutant loops forever; the derived per-test limit (min 1 s here instead of
    # the verifier's 60 s) rejects it as a timeout instead of counting the hang as a kill.
    cfg = {
        "assets": {"qualnames": ["is_prime"], "build_timeout_min_s": 1},
        "allow_ungrounded_hidden": True,
    }
    built = build_pool(tmp_path, cfg)
    units = built.ctx.catalog.list_units()
    timed_out = [u for u in units if "timeout" in u.rejection_reasons]
    assert len(timed_out) == 1
    assert built.validated()
