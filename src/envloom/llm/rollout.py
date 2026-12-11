"""The policy model of a rollout: chat calls to the model *under evaluation* (``docs/08`` §5).

Agent rollouts (offline calibration, batch generation) talk to the target profile's model through
the same HTTP providers as build-time LLM calls (:mod:`envloom.llm.providers`), but they are not
envloom's own LLM use in the sense of ``docs/10``: they are the policy being measured. So they are

* not tier-checked (``Tier.NONE``, role ``rollout``): a rollout is never a build-time or reward
  call;
* not cached: replaying a recorded transcript would not measure the model. The trajectory
  (``envloom.schemas.trajectory``) is the record of what happened;
* accounted per rollout by the runner (``llm_cost`` events with role ``rollout`` and tier 0).

API keys come only from the environment variable named in ``llm.providers.<provider>.api_key_env``
or from keys passed per workspace (``WorkspaceCredentials.inference_api_keys``); they are never
written anywhere.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import httpx
from pydantic import Field, JsonValue

from envloom.config.models import LLMConfig, LLMProviderConfig
from envloom.errors import ConfigError
from envloom.llm.base import LLMMessage, LLMRequest, LLMUsage, Tier
from envloom.llm.providers import LLMProvider, build_provider
from envloom.schemas._base import Record
from envloom.schemas.profile import TargetProfile

__all__ = [
    "PolicyModel",
    "PolicyReply",
    "ProviderPolicyModel",
    "build_policy_model",
    "policy_provider_config",
]

#: Role recorded for rollout calls (``llm_cost`` events).
ROLLOUT_ROLE = "rollout"
#: Request parameters that look like credentials; refused so they never reach logs.
_SECRET_PARAMS = frozenset({"api_key", "authorization", "headers", "extra_headers", "x-api-key"})
#: Environment variable name used internally when a key is passed but config names none.
_PASSED_KEY_VAR = "ENVLOOM_POLICY_API_KEY"


class PolicyReply(Record):
    """One reply of the policy model."""

    text: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    finish_reason: str | None = None


@runtime_checkable
class PolicyModel(Protocol):
    """A chat model driven by an agent harness."""

    @property
    def provider(self) -> str:
        """Provider name (``llm.providers`` key)."""
        ...

    @property
    def model(self) -> str:
        """Model ID as the provider names it."""
        ...

    def chat(self, messages: Sequence[LLMMessage], *, max_tokens: int) -> PolicyReply:
        """Return the model's next reply to ``messages``.

        Raises:
            envloom.llm.providers.LLMProviderError: For HTTP errors and exhausted retries.
            envloom.errors.ConfigError: If the API key is missing.
        """
        ...


class ProviderPolicyModel:
    """:class:`PolicyModel` over an :class:`~envloom.llm.providers.LLMProvider`.

    Args:
        provider: The HTTP provider (OpenAI-compatible or Anthropic Messages API).
        model: Model ID sent to the provider.
        params: Extra request parameters (the profile's ``sampling``); only what is set is sent.
    """

    def __init__(
        self,
        provider: LLMProvider,
        model: str,
        *,
        params: Mapping[str, JsonValue] | None = None,
    ) -> None:
        bad = sorted(_SECRET_PARAMS.intersection(k.lower() for k in params or {}))
        if bad:
            raise ConfigError(f"profile sampling parameters must not carry credentials: {bad}")
        self._provider = provider
        self._model = model
        self._params = dict(params or {})

    @property
    def provider(self) -> str:
        """Provider name."""
        return self._provider.name

    @property
    def model(self) -> str:
        """Model ID."""
        return self._model

    def chat(self, messages: Sequence[LLMMessage], *, max_tokens: int) -> PolicyReply:
        """Send the transcript and return the reply (no cache, no tier check; see module doc)."""
        request = LLMRequest(
            provider=self._provider.name,
            model=self._model,
            messages=list(messages),
            max_tokens=max_tokens,
            params=dict(self._params),
            tier=Tier.NONE,
            role=ROLLOUT_ROLE,
        )
        reply = self._provider.complete(request)
        return PolicyReply(text=reply.text, usage=reply.usage, finish_reason=reply.stop_reason)


def policy_provider_config(llm: LLMConfig, profile: TargetProfile) -> LLMProviderConfig:
    """Connection settings for a profile: ``llm.providers.<profile.provider>``, endpoint applied.

    A profile whose provider is not configured needs an ``endpoint``; it is then treated as an
    OpenAI-compatible endpoint without a key (e.g. a local inference server). To use a key with a
    custom endpoint, add the provider to ``llm.providers`` with its ``api_key_env``.

    Raises:
        ConfigError: If the provider is unknown and the profile has no endpoint.
    """
    cfg = llm.providers.get(profile.provider)
    if cfg is None:
        if not profile.endpoint:
            raise ConfigError(
                f"profile {profile.profile_id!r}: provider {profile.provider!r} is not in "
                "llm.providers and the profile has no endpoint"
            )
        return LLMProviderConfig(api_key_env="", base_url=profile.endpoint, api="openai")
    if profile.endpoint:
        return cfg.model_copy(update={"base_url": profile.endpoint, "api": cfg.api or "openai"})
    return cfg


def build_policy_model(
    llm: LLMConfig,
    profile: TargetProfile,
    *,
    api_keys: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    backoff_s: float = 1.0,
) -> ProviderPolicyModel:
    """The policy model of ``profile`` (see :func:`policy_provider_config`).

    Args:
        llm: The ``llm`` config section (providers).
        profile: Target profile: provider, model, endpoint, sampling.
        api_keys: Keys by provider name, passed per workspace; they take precedence over the
            environment variable named in config and are never stored.
        transport: Injected HTTP transport (tests).
        backoff_s: Base delay between HTTP retries.
    """
    cfg = policy_provider_config(llm, profile)
    env: Mapping[str, str] | None = None
    key = (api_keys or {}).get(profile.provider)
    if key:
        var = cfg.api_key_env or _PASSED_KEY_VAR
        cfg = cfg.model_copy(update={"api_key_env": var})
        env = {var: key}
    provider = build_provider(
        profile.provider, cfg, env=env, transport=transport, backoff_s=backoff_s
    )
    return ProviderPolicyModel(provider, profile.model, params=profile.sampling)
