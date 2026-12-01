"""LLM client interface with tiers and roles (``docs/10-llm-usage-tiers.md``).

Every LLM call in envloom goes through an :class:`LLMClient`. Implementations enforce that the
``(tier, role)`` of a call is enabled for the calling family and record every call in the
record/replay cache (``docs/09`` §4).
"""

from enum import IntEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue

from envloom.schemas._base import Record

__all__ = ["CacheMode", "LLMClient", "LLMMessage", "LLMRequest", "LLMResponse", "LLMUsage", "Tier"]

CacheMode = Literal["record", "replay", "refresh"]


class Tier(IntEnum):
    """LLM usage tiers (D-11)."""

    NONE = 0
    """No LLM anywhere."""
    BUILD_TIME = 1
    """Build-time only, verified by deterministic gates (grounding, naturalization, wording)."""
    AUTHORED_UNITS = 2
    """LLM-authored units that pass the same unit gates."""
    REWARD_JUDGE = 3
    """LLM judge inside a reward. Off by default; only for outputs that cannot be grounded."""


class LLMMessage(Record):
    """One chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(Record):
    """A provider-agnostic LLM request.

    ``tier``, ``role`` and ``seed_path`` are part of the cache key, so the same prompt used for two
    purposes is cached separately and reproducibly.
    """

    provider: str
    model: str
    messages: list[LLMMessage]
    max_tokens: int = Field(default=4096, ge=1)
    params: dict[str, JsonValue] = Field(default_factory=dict)
    tier: Tier
    role: str
    family: str | None = None
    seed_path: str = ""


class LLMUsage(Record):
    """Token usage and cost of one call."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)


class LLMResponse(Record):
    """Response to an :class:`LLMRequest`."""

    text: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    cache_key: str
    from_cache: bool
    stop_reason: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Tier-enforcing, cached LLM client."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return a completion, from the cache when available.

        Raises:
            envloom.errors.ReplayMissError: In ``replay`` mode when the call is not cached.
            envloom.errors.BudgetExceededError: When the call would exceed the configured budget.
            PermissionError: When ``(tier, role)`` is disabled for ``request.family``.
        """
        ...
