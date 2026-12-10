"""Optional Tier-1 LLM helper for the environment build (``docs/03`` §2 step 3, ``docs/10``).

When every heuristic install candidate fails to build or the suite cannot run, an LLM may propose
additional pip requirements. The proposal is only data: each entry must be a plain requirement
specifier (validated by a strict pattern, never executed as a command), and the pipeline accepts
it only if the image then builds and the suite runs (a deterministic check). Calls go through
:class:`envloom.llm.base.LLMClient`, so they are cached and replayable.
"""

import json
import re

from envloom.llm.base import LLMClient, LLMMessage, LLMRequest, Tier
from envloom.onboarding.layout import ProjectLayout

__all__ = ["ROLE", "propose_requirements"]

#: LLM role name of this helper (for tier/role toggles and the cache key).
ROLE = "onboarding_env_helper"

_REQ = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?([<>=!~]=?[A-Za-z0-9.*+!-]+)?$"
)
_MAX_REQUIREMENTS = 20


def propose_requirements(
    llm: LLMClient,
    *,
    provider: str,
    model: str,
    layout: ProjectLayout,
    failure_log: str,
    seed_path: str,
) -> list[str]:
    """Ask the LLM for extra pip requirements; returns only well-formed specifiers (sorted)."""
    prompt = (
        "A Python project's test suite cannot run in a fresh python:3.x-slim container.\n"
        f"Distribution: {layout.dist_name}\nImport packages: {', '.join(layout.import_names)}\n"
        f"Test extras: {layout.test_extras}\nRequirement files: {layout.requirement_files}\n"
        "Last lines of the failing build or test log:\n"
        f"{failure_log[-4000:]}\n\n"
        "Reply with only a JSON array of extra pip requirement specifiers (e.g. "
        '["pytest-mock", "hypothesis>=6"]) needed to run the tests. No commands, no prose.'
    )
    response = llm.complete(
        LLMRequest(
            provider=provider,
            model=model,
            messages=[LLMMessage(role="user", content=prompt)],
            max_tokens=512,
            tier=Tier.BUILD_TIME,
            role=ROLE,
            seed_path=seed_path,
        )
    )
    return parse_requirements(response.text)


def parse_requirements(text: str) -> list[str]:
    """Extract valid requirement specifiers from an LLM reply (anything else is dropped)."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    reqs = {i.strip() for i in items if isinstance(i, str) and _REQ.match(i.strip())}
    return sorted(reqs)[:_MAX_REQUIREMENTS]
