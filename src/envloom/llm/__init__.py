"""LLM access with tiers, roles and record/replay caching (``docs/10``)."""

from envloom.llm.base import LLMClient, LLMMessage, LLMRequest, LLMResponse, LLMUsage, Tier
from envloom.llm.client import CachedLLMClient, RolePolicy, RoleRule, cache_key
from envloom.llm.providers import (
    AnthropicProvider,
    LLMProvider,
    LLMProviderError,
    OpenAICompatibleProvider,
    ProviderReply,
)

__all__ = [
    "AnthropicProvider",
    "CachedLLMClient",
    "LLMClient",
    "LLMMessage",
    "LLMProvider",
    "LLMProviderError",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "OpenAICompatibleProvider",
    "ProviderReply",
    "RolePolicy",
    "RoleRule",
    "Tier",
    "cache_key",
]
