"""LLM client with a mocked HTTP transport only; no request leaves the process (``docs/10``)."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from envloom.config.models import EnvloomConfig, LLMProviderConfig, ModelPricing
from envloom.errors import BudgetExceededError, ConfigError, ReplayMissError
from envloom.events import AsyncEventBus
from envloom.llm import (
    AnthropicProvider,
    CachedLLMClient,
    LLMClient,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMUsage,
    OpenAICompatibleProvider,
    RolePolicy,
    Tier,
    cache_key,
)
from envloom.llm.client import CACHE_PREFIX
from envloom.llm.providers import build_provider
from envloom.schemas.events import Event, LLMCostEvent
from tests.fakes import MemoryStorage

KEY = "sk-test-not-a-real-key-123"
ENV = {"OPENROUTER_API_KEY": KEY, "ANTHROPIC_API_KEY": KEY}

Handler = Callable[[httpx.Request], httpx.Response]


def openai_reply(text: str = "hello", cost: float | None = 0.002) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 10},
    }
    if cost is not None:
        usage["cost"] = cost
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": usage}


class Recorder:
    """Mock transport that records requests and answers from a script."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.requests: list[httpx.Request] = []
        self._responses = list(responses)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def config(**llm: Any) -> EnvloomConfig:
    return EnvloomConfig.model_validate(
        {
            "llm": llm,
            "families": {
                "bugfix": {
                    "enabled": True,
                    "llm": {
                        "naturalize": {"enabled": True},
                        "author_units": {"enabled": False},
                        "judge": {"enabled": True, "tier": 3},
                    },
                },
                "testwrite": {"enabled": False, "llm": {"naturalize": {"enabled": True}}},
            },
        }
    )


def make_client(
    rec: Recorder,
    storage: MemoryStorage | None = None,
    events: AsyncEventBus | None = None,
    **llm: Any,
) -> CachedLLMClient:
    return CachedLLMClient.from_config(
        config(**llm),
        storage or MemoryStorage(),
        events=events,
        env=ENV,
        transport=rec.transport,
        backoff_s=0.0,
    )


def req(client: CachedLLMClient, text: str = "hi", **kw: Any) -> LLMRequest:
    kw.setdefault("tier", Tier.BUILD_TIME)
    kw.setdefault("role", "naturalize")
    kw.setdefault("family", "bugfix")
    return client.make_request([LLMMessage(role="user", content=text)], **kw)


def test_record_then_hit_from_cache() -> None:
    rec = Recorder(httpx.Response(200, json=openai_reply()))
    storage = MemoryStorage()
    client = make_client(rec, storage)
    assert isinstance(client, LLMClient)
    first = client.complete(req(client, seed_path="a/b"))
    assert (first.text, first.from_cache, first.stop_reason) == ("hello", False, "stop")
    assert first.usage.cost_usd == pytest.approx(0.002)
    assert first.usage.cache_read_tokens == 10
    second = client.complete(req(client, seed_path="a/b"))
    assert second.from_cache and second.text == "hello" and second.cache_key == first.cache_key
    assert len(rec.requests) == 1 and client.calls == 1 and client.cache_hits == 1
    assert client.spent_usd == pytest.approx(0.002)
    stored = storage.read_bytes(f"{CACHE_PREFIX}{first.cache_key}.json")
    assert KEY.encode() not in stored
    entry = json.loads(stored)
    assert entry["request"]["role"] == "naturalize" and entry["response"]["text"] == "hello"
    sent = rec.requests[0]
    assert sent.url == "https://openrouter.ai/api/v1/chat/completions"
    assert sent.headers["Authorization"] == f"Bearer {KEY}"
    body = json.loads(sent.content)
    assert body["model"] == "anthropic/claude-haiku-5.5" and body["max_tokens"] == 4096


def test_cache_key_covers_tier_role_seed_but_not_family() -> None:
    client = make_client(Recorder(httpx.Response(200, json=openai_reply())))
    base = req(client, seed_path="s")
    assert cache_key(base) == cache_key(base.model_copy(update={"family": "other"}))
    assert cache_key(base) != cache_key(base.model_copy(update={"seed_path": "t"}))
    assert cache_key(base) != cache_key(base.model_copy(update={"role": "judge"}))
    assert cache_key(base) != cache_key(base.model_copy(update={"params": {"temperature": 0}}))


def test_replay_and_refresh_modes() -> None:
    storage = MemoryStorage()
    rec = Recorder(httpx.Response(200, json=openai_reply("v1")))
    make_client(rec, storage).complete(req(make_client(rec, storage)))
    # Replay needs no key and makes no requests.
    replay = CachedLLMClient.from_config(
        config(cache={"mode": "replay"}), storage, env={}, transport=rec.transport
    )
    assert replay.complete(req(replay)).text == "v1"
    with pytest.raises(ReplayMissError):
        replay.complete(req(replay, "other prompt"))
    rec2 = Recorder(httpx.Response(200, json=openai_reply("v2")))
    refresh = make_client(rec2, storage, cache={"mode": "refresh"})
    assert refresh.complete(req(refresh)).text == "v2"
    assert len(rec2.requests) == 1
    assert make_client(rec2, storage).complete(req(refresh)).text == "v2"


def test_unreadable_cache_entry_is_a_miss() -> None:
    storage = MemoryStorage()
    rec = Recorder(httpx.Response(200, json=openai_reply()))
    client = make_client(rec, storage)
    request = req(client)
    storage.write_bytes(f"{CACHE_PREFIX}{cache_key(request)}.json", b"{broken")
    assert not client.complete(request).from_cache


def test_role_enforcement_happens_before_any_request() -> None:
    rec = Recorder(httpx.Response(200, json=openai_reply()))
    client = make_client(rec)
    with pytest.raises(PermissionError, match="disabled"):
        client.complete(req(client, role="author_units", tier=Tier.AUTHORED_UNITS))
    with pytest.raises(PermissionError, match="disabled"):
        client.complete(req(client, family="testwrite"))  # family disabled
    with pytest.raises(PermissionError, match="disabled"):
        client.complete(req(client, role="unknown"))
    with pytest.raises(PermissionError, match="tier 3"):
        client.complete(req(client, role="judge", tier=Tier.BUILD_TIME))
    with pytest.raises(PermissionError, match="tier 0"):
        client.complete(req(client, tier=Tier.NONE))
    with pytest.raises(PermissionError, match="onboarding"):
        client.complete(req(client, family=None, role="naturalize"))
    with pytest.raises(ValueError, match="credentials"):
        client.complete(req(client, params={"api_key": "x"}))
    assert rec.requests == []
    assert client.complete(req(client, role="judge", tier=Tier.REWARD_JUDGE)).text == "hello"
    assert client.complete(req(client, family=None, role="llm_env_helper")).text == "hello"


def test_role_policy_from_config() -> None:
    policy = RolePolicy.from_config(
        config(), family_configs={"reconstruct": {"llm": {"hint": {"enabled": True}, "x": 1}}}
    )
    assert policy.any_enabled("bugfix") and policy.any_enabled("reconstruct")
    assert not policy.any_enabled("testwrite") and not policy.any_enabled("detect")
    assert policy.any_enabled(None)  # onboarding.llm_env_helper defaults on


def test_budget_blocks_before_spending() -> None:
    rec = Recorder(httpx.Response(200, json=openai_reply(cost=None)))
    pricing = {"anthropic/claude-haiku-5.5": {"input_per_mtok": 1.0, "output_per_mtok": 5.0}}
    client = make_client(rec, budget_usd=0.025, pricing=pricing)
    usage = client.complete(req(client, max_tokens=1000)).usage
    # 90 uncached + 10 cached input tokens at $1/M, 20 output tokens at $5/M.
    assert usage.cost_usd == pytest.approx((100 * 1.0 + 20 * 5.0) / 1e6)
    with pytest.raises(BudgetExceededError, match="budget"):
        client.complete(req(client, "big", max_tokens=5000))  # worst case $0.025 more
    zero = make_client(rec, budget_usd=0.0)
    with pytest.raises(BudgetExceededError):
        zero.complete(req(zero, "x"))
    assert len(rec.requests) == 1


def test_price_and_estimate() -> None:
    client = CachedLLMClient(
        providers={},
        storage=MemoryStorage(),
        policy=RolePolicy(rules={}),
        pricing={"m": ModelPricing(input_per_mtok=2, output_per_mtok=10, cache_read_per_mtok=0.2)},
    )
    usage = LLMUsage(input_tokens=1000, cache_read_tokens=500, output_tokens=100)
    assert client.price("m", usage) == pytest.approx((500 * 2 + 500 * 0.2 + 100 * 10) / 1e6)
    assert client.price("other", usage) is None
    request = LLMRequest(
        provider="p",
        model="m",
        messages=[LLMMessage(role="user", content="x" * 400)],
        max_tokens=10,
        tier=Tier.BUILD_TIME,
        role="r",
    )
    assert client.estimate_cost(request) == pytest.approx((101 * 2 + 10 * 10) / 1e6)
    with pytest.raises(ConfigError, match="unknown LLM provider"):
        client.policy = RolePolicy.model_validate({"rules": {"": {"r": {"enabled": True}}}})
        client.complete(request)


def test_unpriced_model_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    rec = Recorder(httpx.Response(200, json=openai_reply(cost=None)))
    client = make_client(rec)
    client.complete(req(client, "a"))
    client.complete(req(client, "b"))
    assert sum("no price" in r.message for r in caplog.records) == 1
    assert client.spent_usd == 0.0


def test_cost_events() -> None:
    seen: list[Event] = []

    class Sink:
        name = "s"

        def emit(self, event: Event) -> None:
            seen.append(event)

        def close(self) -> None:
            pass

    bus = AsyncEventBus([Sink()])
    client = make_client(Recorder(httpx.Response(200, json=openai_reply())), events=bus)
    client.complete(req(client))
    client.complete(req(client))
    bus.close()
    costs = [e.payload for e in seen if isinstance(e, LLMCostEvent)]
    assert [(c.from_cache, c.cost_usd) for c in costs] == [(False, 0.002), (True, 0.0)]
    assert costs[1].total_cost_usd == pytest.approx(0.002)
    assert costs[0].budget_usd == 10.0 and costs[0].family == "bugfix"


def test_retries_and_errors() -> None:
    rec = Recorder(
        httpx.Response(429, text="slow down"),
        httpx.Response(503, text="busy"),
        httpx.Response(200, json=openai_reply()),
    )
    client = make_client(rec)
    assert client.complete(req(client)).text == "hello"
    assert len(rec.requests) == 3
    bad = make_client(Recorder(httpx.Response(400, text="bad request")))
    with pytest.raises(LLMProviderError, match="HTTP 400"):
        bad.complete(req(bad))
    assert bad.spent_usd == 0.0
    shape = make_client(Recorder(httpx.Response(200, json={"nope": 1})))
    with pytest.raises(LLMProviderError, match="shape"):
        shape.complete(req(shape))
    text = make_client(Recorder(httpx.Response(200, text="<html>")))
    with pytest.raises(LLMProviderError, match="non-JSON"):
        text.complete(req(text))


def test_transport_errors_are_retried_then_raised() -> None:
    calls: list[int] = []

    def fail(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused", request=request)

    provider = OpenAICompatibleProvider(
        "local", "http://127.0.0.1:1/v1", "", transport=httpx.MockTransport(fail), backoff_s=0
    )
    client = CachedLLMClient(
        providers={"local": provider},
        storage=MemoryStorage(),
        policy=RolePolicy.model_validate({"rules": {"f": {"r": {"enabled": True}}}}),
    )
    request = client.make_request(
        [LLMMessage(role="user", content="x")],
        tier=Tier.BUILD_TIME,
        role="r",
        family="f",
        provider="local",
        model="m",
    )
    with pytest.raises(LLMProviderError, match="cannot reach"):
        client.complete(request)
    assert len(calls) == 3


def test_missing_key_error_names_the_variable_not_the_value() -> None:
    rec = Recorder(httpx.Response(200, json=openai_reply()))
    client = CachedLLMClient.from_config(config(), MemoryStorage(), env={}, transport=rec.transport)
    with pytest.raises(ConfigError, match=r"\$OPENROUTER_API_KEY"):
        client.complete(req(client))
    assert rec.requests == []


def test_anthropic_provider() -> None:
    rec = Recorder(
        httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}],
                "usage": {"input_tokens": 12, "output_tokens": 3, "cache_read_input_tokens": 4},
                "stop_reason": "end_turn",
            },
        )
    )
    provider = build_provider(
        "anthropic",
        LLMProviderConfig(api_key_env="ANTHROPIC_API_KEY"),
        env=ENV,
        transport=rec.transport,
    )
    assert isinstance(provider, AnthropicProvider)
    reply = provider.complete(
        LLMRequest(
            provider="anthropic",
            model="claude-haiku-5-5",
            messages=[
                LLMMessage(role="system", content="be brief"),
                LLMMessage(role="user", content="hello"),
            ],
            tier=Tier.BUILD_TIME,
            role="r",
        )
    )
    assert reply.text == "Hi there" and reply.usage.cache_read_tokens == 4
    sent = rec.requests[0]
    assert sent.url == "https://api.anthropic.com/v1/messages"
    assert sent.headers["x-api-key"] == KEY
    body = json.loads(sent.content)
    assert body["system"] == "be brief" and body["messages"] == [
        {"role": "user", "content": "hello"}
    ]
    assert "temperature" not in body
    bad = Recorder(httpx.Response(200, json={"content": None}))
    p2 = build_provider(
        "x", LLMProviderConfig(api_key_env="", api="anthropic"), transport=bad.transport
    )
    with pytest.raises(LLMProviderError, match="shape"):
        p2.complete(
            LLMRequest(provider="x", model="m", messages=[], tier=Tier.BUILD_TIME, role="r")
        )
    assert "x-api-key" not in bad.requests[0].headers


def test_build_provider_inference() -> None:
    assert isinstance(
        build_provider("vllm", LLMProviderConfig(api_key_env="", base_url="http://h/v1")),
        OpenAICompatibleProvider,
    )
    with pytest.raises(ConfigError, match="base_url"):
        build_provider("custom", LLMProviderConfig(api_key_env="K"))
