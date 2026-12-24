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
from envloom.llm.rollout import (
    PolicyModel,
    PolicyReply,
    ProviderPolicyModel,
    build_policy_model,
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
    "PolicyModel",
    "PolicyReply",
    "ProviderPolicyModel",
    "ProviderReply",
    "RolePolicy",
    "RoleRule",
    "Tier",
    "build_policy_model",
    "cache_key",
]
