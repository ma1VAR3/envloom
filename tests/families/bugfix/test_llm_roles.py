"""Edge cases of the Tier-1 LLM roles (all with a fake client)."""

import json

from envloom.families.bugfix.config import GroundingJudgesConfig, NaturalizeRoleConfig
from envloom.families.bugfix.llm_roles import (
    Passage,
    find_leak_markers,
    ground_unit,
    naturalize_function,
    parse_docs_index,
    select_passages,
)
from envloom.llm.base import LLMRequest
from tests.families.bugfix.conftest import FakeLLM

CLEAN = '    def push(self, item):\n        """Add ``item``."""\n        return 1\n'
SHIPPED = '    def push(self, item):\n        """Add ``item``."""\n        return 2\n'
PASSAGE = Passage("p1", "`push` returns one. It never returns two.", "docs/api.md")


def test_parse_docs_index_tolerant_and_excludes_changelogs() -> None:
    text = "\n".join(
        [
            json.dumps({"id": "b", "text": "B", "path": "docs/b.md"}),
            json.dumps({"passage_id": "a", "text": "A", "kind": "docstring"}),
            json.dumps({"passage_id": "c", "text": "C", "source": "CHANGELOG.md"}),
            json.dumps({"passage_id": "d"}),
            "",
        ]
    )
    passages = parse_docs_index(text)
    assert [p.passage_id for p in passages] == ["a", "b"]
    assert passages[1].source == "docs/b.md" and passages[0].kind == "docstring"


def test_select_passages_includes_docstring() -> None:
    chosen = select_passages([PASSAGE, Passage("z", "unrelated", "x")], "S.push", CLEAN, "m.py", 5)
    assert [p.passage_id for p in chosen] == ["p1", "docstring:m.py::S.push"]
    assert select_passages([PASSAGE], "S.push", CLEAN, "m.py", 1) == [PASSAGE]


def test_leak_markers_only_count_new_words() -> None:
    assert find_leak_markers("x = 1  # TODO later", "x = 2  # TODO later") == []
    assert find_leak_markers("x = 1", "x = 2  # bug: regression") == ["bug", "regression"]


def _judges(*answers: dict[str, str] | str) -> FakeLLM:
    it = iter(answers)

    def answer(request: LLMRequest) -> str:
        nxt = next(it)
        return nxt if isinstance(nxt, str) else json.dumps(nxt)

    return FakeLLM({"grounding_judge": answer})


def _ground(
    llm: FakeLLM, cfg: GroundingJudgesConfig | None = None, passages: list[Passage] | None = None
) -> str:
    result = ground_unit(
        llm,
        cfg or GroundingJudgesConfig(),
        file="m.py",
        qualname="S.push",
        clean_text=CLEAN,
        shipped_text=SHIPPED,
        passages=[PASSAGE] if passages is None else passages,
        seed_path="t",
    )
    return "ok" if result.verified else result.reason


def test_grounding_outcomes() -> None:
    yes = {"verdict": "contradicts", "passage_id": "p1", "quote": "It never returns two."}
    shorter = dict(yes, quote="never returns two")
    assert _ground(_judges(yes, shorter)) == "ok"
    assert _ground(_judges(yes, {"verdict": "consistent"})) == "not_contradicted"
    assert _ground(_judges(yes, dict(yes, passage_id="other"))) == "judges_disagree"
    assert _ground(_judges(yes, dict(yes, quote="returns one"))) == "judges_disagree"
    bad = dict(yes, quote="paraphrase")
    assert _ground(_judges(bad, bad)) == "quote_not_verbatim"
    assert _ground(_judges("not json", "{broken")) == "not_contradicted"
    assert _ground(_judges(), passages=[]) == "no_passages"
    one = GroundingJudgesConfig(models=["m1"])
    assert _ground(_judges(), one) == "needs_two_judges"
    single = GroundingJudgesConfig(models=["m1"], require_agreement=False)
    assert _ground(_judges(yes), single) == "ok"


def _naturalize(reply: str) -> tuple[str | None, str]:
    llm = FakeLLM({"naturalize": lambda r: reply})
    text, _, reason = naturalize_function(
        llm,
        NaturalizeRoleConfig(),
        file="m.py",
        qualname="S.push",
        clean_text=CLEAN,
        shipped_text=SHIPPED,
        seed_path="t",
    )
    return text, reason


def test_naturalize_checks() -> None:
    body = 'def push(self, item):\n    """Add ``item``."""\n    return 1 + 1\n'
    text, reason = _naturalize(f"```python\n{body}```")
    assert reason == "" and text is not None and text.startswith("    def push")
    assert _naturalize("no fence")[1] == "no_code_block"
    assert _naturalize("```python\ndef (:\n```")[1] == "unparsable"
    assert _naturalize("```python\ndef pop(self):\n    return 2\n```")[1] == "renamed"
    clean = 'def push(self, item):\n    """Add ``item``."""\n    return 1\n'
    assert _naturalize(f"```python\n{clean}```")[1] == "reverted_to_clean"
    marked = 'def push(self, item):\n    """Add ``item``."""\n    return 2  # mutant\n'
    assert _naturalize(f"```python\n{marked}```")[1] == "leak_marker"
