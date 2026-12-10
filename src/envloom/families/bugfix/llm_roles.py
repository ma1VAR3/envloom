"""Tier-1 LLM roles of the ``bugfix`` family: grounding judges and naturalization.

Every LLM output is checked deterministically before use (``docs/10`` §1):

- **Grounding** (D-17): two judges must independently answer ``contradicts`` and cite the same
  passage with overlapping quotes; the accepted quote (the shorter one when one contains the
  other [DEFAULT]) must be ≤ 300 characters and occur verbatim in the passage text.
- **Naturalization** (D-23): the rewritten function must parse, keep the function's name, differ
  from the clean version and carry no leak markers. Behavioral equivalence (same failing test set
  as the raw mutant) is checked afterwards with test runs by the asset builder.
"""

import ast
import json
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field

from envloom.families.bugfix.config import GroundingJudgesConfig, NaturalizeRoleConfig
from envloom.llm.base import LLMClient, LLMMessage, LLMRequest, Tier
from envloom.materialize.verifier_kit import parse_function_text
from envloom.mutation.operators import OPERATORS

__all__ = [
    "MAX_QUOTE_CHARS",
    "GroundingResult",
    "Passage",
    "find_leak_markers",
    "ground_unit",
    "naturalize_function",
    "parse_docs_index",
    "select_passages",
]

MAX_QUOTE_CHARS = 300
_FAMILY = "bugfix"
_LEAK_RE = re.compile(
    r"\b(bugs?|buggy|regress\w*|mutant\w*|mutat\w*|todo|fixme|xxx|hack|broken|wrong|"
    + "|".join(OPERATORS)
    + r")\b",
    re.IGNORECASE,
)
_EXCLUDED_DOCS = re.compile(r"(changelog|changes|history|news|release[-_ ]?notes)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Passage:
    """One documentation passage of the docs index (``docs/03`` §2 step 7)."""

    passage_id: str
    text: str
    source: str = ""
    kind: str = "markdown"


@dataclass(slots=True)
class GroundingResult:
    """Outcome of the grounding audit of one unit."""

    verified: bool
    passage_id: str | None = None
    quote: str | None = None
    source: str | None = None
    kind: str | None = None
    judges: list[dict[str, str]] = field(default_factory=list)
    llm_calls: list[str] = field(default_factory=list)
    reason: str = ""

    def evidence(self) -> dict[str, object]:
        """The ``evidence.grounding`` payload (``docs/05`` §1.3)."""
        return {
            "passage_id": self.passage_id,
            "quote": self.quote,
            "source": self.source,
            "kind": self.kind,
            "judges": list(self.judges),
            "verified": self.verified,
        }


def find_leak_markers(clean: str, shipped: str) -> list[str]:
    """Marker words more frequent in ``shipped`` than in ``clean`` (``docs/05`` §1.2 step 7)."""
    found = []
    for word in sorted({m.group(0).lower() for m in _LEAK_RE.finditer(shipped)}):
        pattern = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
        if len(pattern.findall(shipped)) > len(pattern.findall(clean)):
            found.append(word)
    return found


def parse_docs_index(text: str) -> list[Passage]:
    """Parse ``docs_index.jsonl`` tolerantly; changelog-like sources are excluded from grounding."""
    passages = []
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("passage_id") or row.get("id")
        body = row.get("text")
        if not isinstance(pid, str) or not isinstance(body, str):
            continue
        source = str(row.get("source") or row.get("path") or "")
        kind = str(row.get("kind") or row.get("source_kind") or row.get("type") or "markdown")
        if kind == "changelog" or _EXCLUDED_DOCS.search(source):
            continue
        passages.append(Passage(pid, body, source, kind))
    return sorted(passages, key=lambda p: p.passage_id)


def select_passages(
    passages: Sequence[Passage], qualname: str, clean_text: str, file: str, limit: int
) -> list[Passage]:
    """Candidate passages for a function: those naming it, plus its own docstring.

    The function's docstring is added as passage ``docstring:<file>::<qualname>`` because
    docstrings (including examples) are part of the documented behavior (``docs/05`` §1.2).
    """
    name = qualname.split(".")[-1]
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    chosen = [p for p in passages if pattern.search(p.text)]
    node = parse_function_text(clean_text)
    doc = ast.get_docstring(node, clean=False) if node is not None else None
    if doc:
        chosen.append(Passage(f"docstring:{file}::{qualname}", doc, file, "docstring"))
    chosen.sort(key=lambda p: (p.kind == "docstring", p.passage_id))
    return chosen[:limit]


def _extract_json(text: str) -> dict[str, object] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_JUDGE_SYSTEM = (
    "You audit planted regressions for fairness. Documentation is the specification. Decide "
    "whether the CHANGED function now behaves in a way that a documentation passage explicitly "
    "contradicts. Answer only with a JSON object."
)


def ground_unit(
    llm: LLMClient,
    cfg: GroundingJudgesConfig,
    *,
    file: str,
    qualname: str,
    clean_text: str,
    shipped_text: str,
    passages: Sequence[Passage],
    seed_path: str,
) -> GroundingResult:
    """Run the two-judge grounding audit (D-17) and verify the quote deterministically."""
    if not passages:
        return GroundingResult(verified=False, reason="no_passages")
    if len(cfg.models) < 2 and cfg.require_agreement:
        return GroundingResult(verified=False, reason="needs_two_judges")
    listing = "\n\n".join(f"[{p.passage_id}] ({p.source})\n{p.text}" for p in passages)
    prompt = (
        f"File: {file}\nFunction: {qualname}\n\n"
        f"ORIGINAL function:\n```python\n{clean_text}```\n\n"
        f"CHANGED function:\n```python\n{shipped_text}```\n\n"
        f"Documentation passages:\n{listing}\n\n"
        'Respond with {"verdict": "contradicts" | "consistent" | "unclear", "passage_id": '
        '"<id>", "quote": "<verbatim excerpt of at most 300 characters from that passage that '
        'the CHANGED behavior contradicts>"}.'
    )
    by_id = {p.passage_id: p for p in passages}
    result = GroundingResult(verified=False)
    answers: list[tuple[str, str, str]] = []
    for i, model in enumerate(cfg.models[:2]):
        response = llm.complete(
            LLMRequest(
                provider=cfg.provider,
                model=model,
                messages=[
                    LLMMessage(role="system", content=_JUDGE_SYSTEM),
                    LLMMessage(role="user", content=prompt),
                ],
                max_tokens=600,
                tier=Tier.BUILD_TIME,
                role="grounding_judge",
                family=_FAMILY,
                seed_path=f"{seed_path}/judge{i}",
            )
        )
        result.llm_calls.append(response.cache_key)
        data = _extract_json(response.text) or {}
        verdict = str(data.get("verdict", "unclear"))
        pid = str(data.get("passage_id", ""))
        quote = str(data.get("quote", "")).strip()
        result.judges.append({"model": model, "verdict": verdict, "passage_id": pid, "span": quote})
        answers.append((verdict, pid, quote))
    if not cfg.require_agreement:
        answers = answers[:1]
    if any(v != "contradicts" for v, _, _ in answers):
        result.reason = "not_contradicted"
        return result
    pids = {pid for _, pid, _ in answers}
    if len(pids) != 1 or next(iter(pids)) not in by_id:
        result.reason = "judges_disagree"
        return result
    quotes = sorted((q for _, _, q in answers), key=len)
    quote = quotes[0]
    if not quote or any(quote not in q for q in quotes):
        result.reason = "judges_disagree"
        return result
    passage = by_id[next(iter(pids))]
    if len(quote) > MAX_QUOTE_CHARS or quote not in passage.text:
        result.reason = "quote_not_verbatim"
        return result
    result.verified = True
    result.passage_id = passage.passage_id
    result.quote = quote
    result.source = passage.source
    result.kind = passage.kind
    return result


_NATURALIZE_SYSTEM = (
    "You rewrite code so that a deliberate behavior change looks like an ordinary, plausible "
    "edit by the original authors. You never change behavior."
)
_FENCE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def naturalize_function(
    llm: LLMClient,
    cfg: NaturalizeRoleConfig,
    *,
    file: str,
    qualname: str,
    clean_text: str,
    shipped_text: str,
    seed_path: str,
) -> tuple[str | None, str, str]:
    """Ask for a naturalized version of ``shipped_text``; check it syntactically.

    Returns:
        ``(text, cache_key, reason)``: the naturalized function re-indented like the original
        (``None`` if rejected), the LLM cache key and a rejection reason (empty on success).
    """
    prompt = (
        f"File: {file}\nFunction: {qualname}\n\n"
        f"Original version:\n```python\n{clean_text}```\n\n"
        f"Changed version (keep EXACTLY this behavior):\n```python\n{shipped_text}```\n\n"
        "Rewrite the changed version so the change looks natural in the style of the "
        "surrounding code: remove artifacts such as `x - 1 + 1`, `not (a < b)`, odd constants, "
        "dead branches or empty `pass` blocks. Behavior must stay identical to the changed "
        "version for every input. Keep the signature, decorators and docstring unchanged. Do "
        "not add comments. Return only the full function in one ```python block."
    )
    response = llm.complete(
        LLMRequest(
            provider=cfg.provider,
            model=cfg.model,
            messages=[
                LLMMessage(role="system", content=_NATURALIZE_SYSTEM),
                LLMMessage(role="user", content=prompt),
            ],
            max_tokens=4096,
            tier=Tier.BUILD_TIME,
            role="naturalize",
            family=_FAMILY,
            seed_path=seed_path,
        )
    )
    match = _FENCE.search(response.text)
    if match is None:
        return None, response.cache_key, "no_code_block"
    code = textwrap.dedent(match.group(1))
    indent = len(shipped_text) - len(shipped_text.lstrip(" "))
    code = textwrap.indent(code, " " * indent) if indent else code
    if not code.endswith("\n"):
        code += "\n"
    node = parse_function_text(code)
    original = parse_function_text(shipped_text)
    if node is None or original is None:
        return None, response.cache_key, "unparsable"
    if node.name != original.name:
        return None, response.cache_key, "renamed"
    if code == clean_text:
        return None, response.cache_key, "reverted_to_clean"
    if find_leak_markers(clean_text, code):
        return None, response.cache_key, "leak_marker"
    return code, response.cache_key, ""
