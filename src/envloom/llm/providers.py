"""LLM providers over HTTP (``docs/10``, D-30).

Two wire protocols cover every supported endpoint: OpenAI-compatible chat completions (OpenRouter,
the default; self-hosted vLLM; gateways) and the Anthropic Messages API. Both use ``httpx`` directly
instead of vendor SDKs: one small dependency, no vendor code paths, and tests inject a mock
transport so no request ever leaves the process.

API keys are read from the environment variable named in config at call time, so replaying from
the cache needs no key, and keys never reach envloom's files, events or logs.
"""

import logging
import os
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import JsonValue

from envloom.config.models import LLMProviderConfig
from envloom.errors import ConfigError, EnvloomError
from envloom.llm.base import LLMRequest, LLMUsage
from envloom.schemas._base import Record

__all__ = [
    "AnthropicProvider",
    "LLMProvider",
    "LLMProviderError",
    "OpenAICompatibleProvider",
    "ProviderReply",
    "build_provider",
]

_log = logging.getLogger(__name__)
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"


class LLMProviderError(EnvloomError):
    """A provider rejected a request or could not be reached after retries."""


class ProviderReply(Record):
    """What a provider returns for one request (before caching)."""

    text: str
    usage: LLMUsage
    stop_reason: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """Sends one request to a model endpoint."""

    name: str

    def complete(self, request: LLMRequest) -> ProviderReply:
        """Return the model's reply.

        Raises:
            LLMProviderError: For HTTP errors and exhausted retries.
            ConfigError: If the API key variable is unset.
        """
        ...


class _HttpProvider:
    """Shared HTTP plumbing: key lookup, retries with backoff, error messages without secrets."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key_env: str,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        backoff_s: float = 1.0,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._env = env
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def _api_key(self) -> str | None:
        if not self._api_key_env:
            return None
        env = os.environ if self._env is None else self._env
        key = env.get(self._api_key_env)
        if not key:
            raise ConfigError(
                f"LLM provider {self.name!r} needs an API key in ${self._api_key_env} "
                "(set it in the environment, e.g. via `uv run --env-file .env`)"
            )
        return key

    def _post(self, path: str, body: Mapping[str, Any], headers: Mapping[str, str]) -> Any:
        url = f"{self.base_url}{path}"
        attempt = 0
        while True:
            try:
                resp = self._client.post(url, json=dict(body), headers=dict(headers))
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise LLMProviderError(f"{self.name}: cannot reach {url}: {exc!r}") from None
            else:
                if resp.status_code < 400:
                    try:
                        return resp.json()
                    except ValueError:
                        raise LLMProviderError(
                            f"{self.name}: non-JSON response from {url}"
                        ) from None
                if resp.status_code not in _RETRY_STATUS or attempt >= self._max_retries:
                    raise LLMProviderError(
                        f"{self.name}: HTTP {resp.status_code} from {url}: {resp.text[:500]}"
                    )
            attempt += 1
            delay = self._backoff_s * 2 ** (attempt - 1)
            _log.warning("%s: retrying in %.1fs (attempt %d)", self.name, delay, attempt + 1)
            self._sleep(delay)

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._client.close()


def _int(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


class OpenAICompatibleProvider(_HttpProvider):
    """Chat completions over any OpenAI-compatible endpoint (OpenRouter by default)."""

    def complete(self, request: LLMRequest) -> ProviderReply:
        """POST ``/chat/completions``."""
        headers = {"Content-Type": "application/json"}
        key = self._api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body: dict[str, JsonValue] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_tokens,
        }
        body.update(request.params)
        data = self._post("/chat/completions", body, headers)
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMProviderError(f"{self.name}: unexpected response shape") from None
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cost = usage.get("cost")  # OpenRouter reports the charged cost in USD (verify)
        return ProviderReply(
            text=str(text),
            stop_reason=choice.get("finish_reason"),
            usage=LLMUsage(
                input_tokens=_int(usage.get("prompt_tokens")),
                output_tokens=_int(usage.get("completion_tokens")),
                cache_read_tokens=_int(details.get("cached_tokens")),
                cost_usd=float(cost) if isinstance(cost, int | float) and cost >= 0 else None,
            ),
        )


class AnthropicProvider(_HttpProvider):
    """The Anthropic Messages API.

    Only parameters given in ``request.params`` are sent, since some models reject sampling
    parameters (``docs/09`` §4).
    """

    def complete(self, request: LLMRequest) -> ProviderReply:
        """POST ``/v1/messages``."""
        headers = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
        key = self._api_key()
        if key:
            headers["x-api-key"] = key
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        body: dict[str, JsonValue] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in request.messages
                if m.role != "system"
            ],
        }
        if system:
            body["system"] = system
        body.update(request.params)
        data = self._post("/v1/messages", body, headers)
        try:
            blocks = data["content"]
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        except (KeyError, TypeError, AttributeError):
            raise LLMProviderError(f"{self.name}: unexpected response shape") from None
        usage = data.get("usage") or {}
        return ProviderReply(
            text=text,
            stop_reason=data.get("stop_reason"),
            usage=LLMUsage(
                input_tokens=_int(usage.get("input_tokens")),
                output_tokens=_int(usage.get("output_tokens")),
                cache_read_tokens=_int(usage.get("cache_read_input_tokens")),
            ),
        )


def build_provider(
    name: str,
    cfg: LLMProviderConfig,
    *,
    env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    backoff_s: float = 1.0,
) -> LLMProvider:
    """Build a provider from ``llm.providers.<name>``."""
    api = cfg.api or ("anthropic" if name == "anthropic" and cfg.base_url is None else "openai")
    kwargs: dict[str, Any] = {
        "timeout_s": cfg.timeout_s,
        "max_retries": cfg.max_retries,
        "backoff_s": backoff_s,
        "env": env,
        "transport": transport,
    }
    if api == "anthropic":
        return AnthropicProvider(
            name, cfg.base_url or ANTHROPIC_BASE_URL, cfg.api_key_env, **kwargs
        )
    if cfg.base_url is None:
        raise ConfigError(f"llm.providers.{name} needs a base_url (OpenAI-compatible endpoint)")
    return OpenAICompatibleProvider(name, cfg.base_url, cfg.api_key_env, **kwargs)
