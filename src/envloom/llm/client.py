"""The concrete :class:`~envloom.llm.LLMClient`: tiers, record/replay cache, budget, cost events.

Every call (``docs/10`` §3, ``docs/09`` §4):

1. is refused with :class:`PermissionError` unless its ``(tier, role)`` is enabled for the calling
   family (:class:`RolePolicy`);
2. is looked up in the record/replay cache at ``cache/llm/<key>.json`` in workspace storage, where
   ``key = SHA256(canonical_json({provider, model, params, messages, tier, role, seed_path}))``;
3. on a miss (or in ``refresh`` mode) is checked against the budget, sent to the provider, stored,
   and its cost added to the running total;
4. emits an ``llm_cost`` event.
"""

import logging
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import httpx
from pydantic import JsonValue, ValidationError

from envloom.config.models import EnvloomConfig, LLMDefaults, ModelPricing
from envloom.errors import BudgetExceededError, ConfigError, ReplayMissError
from envloom.events.base import EventBus
from envloom.events.bus import new_event
from envloom.ids import canonical_json, sha256_hex
from envloom.llm.base import (
    CacheMode,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Tier,
)
from envloom.llm.providers import LLMProvider, build_provider
from envloom.schemas._base import Record
from envloom.schemas.events import LLMCostEvent, LLMCostPayload
from envloom.storage.base import Storage

__all__ = ["CACHE_PREFIX", "CachedLLMClient", "RolePolicy", "RoleRule", "cache_key"]

_log = logging.getLogger(__name__)

#: Storage prefix of the record/replay cache (``docs/02`` §3).
CACHE_PREFIX = "cache/llm/"
#: Request parameters that look like credentials; refused so they never reach the cache.
_SECRET_PARAMS = frozenset({"api_key", "authorization", "headers", "extra_headers", "x-api-key"})
#: Rough characters per token for pre-call cost estimates.
_CHARS_PER_TOKEN = 4


class RoleRule(Record):
    """Whether one LLM role is enabled for one family, and the tier it must be called at."""

    enabled: bool = False
    tier: Tier | None = None


class RolePolicy(Record):
    """Per-family, per-role LLM toggles (``docs/10`` §2).

    ``rules[family][role]``; the key ``""`` holds roles of family-independent callers such as
    onboarding (``onboarding.llm_env_helper``).
    """

    rules: dict[str, dict[str, RoleRule]]

    @classmethod
    def from_config(
        cls,
        config: EnvloomConfig,
        family_configs: Mapping[str, Mapping[str, JsonValue]] | None = None,
    ) -> "RolePolicy":
        """Read toggles from ``families.<name>.llm.<role>`` and ``onboarding.llm_*``.

        Args:
            config: The effective configuration.
            family_configs: Effective (defaults applied) family settings, e.g. from each family's
                ``config_model()``; falls back to the raw ``families`` mapping.
        """
        effective: dict[str, Mapping[str, JsonValue]] = dict(config.families)
        effective.update(family_configs or {})
        rules: dict[str, dict[str, RoleRule]] = {}
        for family, fcfg in sorted(effective.items()):
            family_on = bool(fcfg.get("enabled", True))
            roles = fcfg.get("llm")
            if not isinstance(roles, Mapping):
                continue
            rules[family] = {}
            for role, rcfg in sorted(roles.items()):
                if not isinstance(rcfg, Mapping):
                    continue
                tier = rcfg.get("tier")
                rules[family][role] = RoleRule(
                    enabled=family_on and bool(rcfg.get("enabled", False)),
                    tier=Tier(tier) if isinstance(tier, int) else None,
                )
        onboarding = config.onboarding.model_dump()
        rules[""] = {
            name: RoleRule(enabled=bool(value.get("enabled", False)), tier=Tier.BUILD_TIME)
            for name, value in sorted(onboarding.items())
            if name.startswith("llm_") and isinstance(value, Mapping)
        }
        return cls(rules=rules)

    def check(self, family: str | None, role: str, tier: Tier) -> None:
        """Raise :class:`PermissionError` unless ``role`` at ``tier`` is enabled for ``family``."""
        who = family or "onboarding"
        if tier == Tier.NONE:
            raise PermissionError(f"{who}: an LLM call at tier 0 is a contradiction")
        rule = self.rules.get(family or "", {}).get(role)
        if rule is None or not rule.enabled:
            raise PermissionError(
                f"LLM role {role!r} is disabled for {who} (enable it under "
                f"{'families.' + family + '.llm.' if family else 'onboarding.'}{role})"
            )
        if rule.tier is not None and rule.tier != tier:
            raise PermissionError(
                f"LLM role {role!r} of {who} is configured for tier {int(rule.tier)}, "
                f"called at tier {int(tier)}"
            )

    def any_enabled(self, family: str | None) -> bool:
        """Whether at least one role is enabled for ``family``."""
        return any(r.enabled for r in self.rules.get(family or "", {}).values())


def cache_key(request: LLMRequest) -> str:
    """The record/replay key of a request (``docs/09`` §4). ``family`` is not part of it."""
    material = {
        "provider": request.provider,
        "model": request.model,
        "params": {"max_tokens": request.max_tokens, **request.params},
        "messages": [m.model_dump() for m in request.messages],
        "tier": int(request.tier),
        "role": request.role,
        "seed_path": request.seed_path,
    }
    return sha256_hex(canonical_json(material))


class CachedLLMClient:
    """Tier-enforcing, budgeted, record/replay-cached LLM client.

    Args:
        providers: Providers by name (``LLMRequest.provider``).
        storage: Workspace storage holding ``cache/llm/``.
        policy: Role toggles.
        mode: ``record`` (default), ``replay`` (a miss is an error) or ``refresh``.
        budget_usd: Hard cap on spend by this client; ``None`` disables the cap.
        pricing: Per-model prices used when a provider does not report the cost of a call.
        defaults: Provider and model used by :meth:`make_request` when none is given.
        events: Bus receiving ``llm_cost`` events.
        tool_version: Recorded in cache entries.
    """

    def __init__(
        self,
        *,
        providers: Mapping[str, LLMProvider],
        storage: Storage,
        policy: RolePolicy,
        mode: CacheMode = "record",
        budget_usd: float | None = None,
        pricing: Mapping[str, ModelPricing] | None = None,
        defaults: LLMDefaults | None = None,
        events: EventBus | None = None,
        tool_version: str = "0.0.0",
    ) -> None:
        self._providers = dict(providers)
        self._storage = storage
        self.policy = policy
        self.mode: CacheMode = mode
        self.budget_usd = budget_usd
        self._pricing = dict(pricing or {})
        self.defaults = defaults or LLMDefaults()
        self._events = events
        self._tool_version = tool_version
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0
        self._unpriced_warned: set[str] = set()
        self.calls = 0
        """Provider calls made (cache misses)."""
        self.cache_hits = 0

    @classmethod
    def from_config(
        cls,
        config: EnvloomConfig,
        storage: Storage,
        *,
        family_configs: Mapping[str, Mapping[str, JsonValue]] | None = None,
        events: EventBus | None = None,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        backoff_s: float = 1.0,
        tool_version: str = "0.0.0",
    ) -> "CachedLLMClient":
        """Build a client from the ``llm`` section (providers are created eagerly, keys lazily)."""
        providers = {
            name: build_provider(name, pcfg, env=env, transport=transport, backoff_s=backoff_s)
            for name, pcfg in sorted(config.llm.providers.items())
        }
        return cls(
            providers=providers,
            storage=storage,
            policy=RolePolicy.from_config(config, family_configs),
            mode=config.llm.cache.mode,
            budget_usd=config.llm.budget_usd,
            pricing=config.llm.pricing,
            defaults=config.llm.defaults,
            events=events,
            tool_version=tool_version,
        )

    # --- accounting ---
    @property
    def spent_usd(self) -> float:
        """Spend on provider calls so far (cache hits cost nothing)."""
        return self._spent

    def price(self, model: str, usage: LLMUsage) -> float | None:
        """Cost of ``usage`` from the pricing table, or ``None`` if the model has no price."""
        p = self._pricing.get(model)
        if p is None:
            return None
        cached = min(usage.cache_read_tokens, usage.input_tokens)
        cached_rate = (
            p.cache_read_per_mtok if p.cache_read_per_mtok is not None else p.input_per_mtok
        )
        return (
            (usage.input_tokens - cached) * p.input_per_mtok
            + cached * cached_rate
            + usage.output_tokens * p.output_per_mtok
        ) / 1e6

    def estimate_cost(self, request: LLMRequest) -> float | None:
        """Worst-case cost of ``request``: prompt size estimate plus ``max_tokens`` of output."""
        chars = sum(len(m.content) for m in request.messages)
        return self.price(
            request.model,
            LLMUsage(input_tokens=chars // _CHARS_PER_TOKEN + 1, output_tokens=request.max_tokens),
        )

    def _reserve(self, request: LLMRequest) -> float:
        estimate = self.estimate_cost(request) or 0.0
        with self._lock:
            committed = self._spent + self._reserved
            if self.budget_usd is not None and (
                committed >= self.budget_usd or committed + estimate > self.budget_usd
            ):
                raise BudgetExceededError(
                    f"LLM budget exceeded: ${committed:.4f} spent or reserved, next call may cost "
                    f"up to ${estimate:.4f}, budget ${self.budget_usd:.2f} (llm.budget_usd)"
                )
            self._reserved += estimate
        return estimate

    def _settle(self, reserved: float, cost: float | None) -> float:
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved)
            self._spent += cost or 0.0
            return self._spent

    # --- requests ---
    def make_request(
        self,
        messages: Sequence[LLMMessage],
        *,
        tier: Tier,
        role: str,
        family: str | None = None,
        seed_path: str = "",
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        params: Mapping[str, JsonValue] | None = None,
    ) -> LLMRequest:
        """Build a request, filling provider, model and ``max_tokens`` from ``llm.defaults``."""
        return LLMRequest(
            provider=provider or self.defaults.provider,
            model=model or self.defaults.model,
            messages=list(messages),
            max_tokens=max_tokens or self.defaults.max_tokens,
            params=dict(params or {}),
            tier=tier,
            role=role,
            family=family,
            seed_path=seed_path,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return a completion, from the cache when available (see the module docstring)."""
        self.policy.check(request.family, request.role, request.tier)
        bad = sorted(_SECRET_PARAMS.intersection(k.lower() for k in request.params))
        if bad:
            raise ValueError(f"LLM request params must not carry credentials: {bad}")
        key = cache_key(request)
        storage_key = f"{CACHE_PREFIX}{key}.json"
        if self.mode != "refresh":
            hit = self._load(storage_key)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                self._emit(request, key, hit.usage, from_cache=True, cost=0.0)
                return hit.model_copy(update={"cache_key": key, "from_cache": True})
            if self.mode == "replay":
                raise ReplayMissError(
                    f"LLM call not in the replay cache (role {request.role!r}, model "
                    f"{request.model!r}, key {key}); run in 'record' mode to fill it"
                )
        provider = self._providers.get(request.provider)
        if provider is None:
            raise ConfigError(
                f"unknown LLM provider {request.provider!r} (configured: "
                f"{', '.join(sorted(self._providers)) or 'none'})"
            )
        reserved = self._reserve(request)
        try:
            reply = provider.complete(request)
        except BaseException:
            self._settle(reserved, 0.0)
            raise
        cost = reply.usage.cost_usd
        if cost is None:
            cost = self.price(request.model, reply.usage)
        if cost is None and request.model not in self._unpriced_warned:
            self._unpriced_warned.add(request.model)
            _log.warning(
                "no price for model %r and the provider reported none; its calls do not count "
                "against llm.budget_usd (add llm.pricing.%s)",
                request.model,
                request.model,
            )
        usage = reply.usage.model_copy(update={"cost_usd": cost})
        total = self._settle(reserved, cost)
        with self._lock:
            self.calls += 1
        response = LLMResponse(
            text=reply.text,
            usage=usage,
            cache_key=key,
            from_cache=False,
            stop_reason=reply.stop_reason,
        )
        self._store(storage_key, request, response)
        self._emit(request, key, usage, from_cache=False, cost=cost, total=total)
        return response

    # --- cache and events ---
    def _load(self, storage_key: str) -> LLMResponse | None:
        if not self._storage.exists(storage_key):
            return None
        try:
            entry = LLMCacheEntry.model_validate_json(self._storage.read_bytes(storage_key))
        except (ValidationError, ValueError) as exc:
            _log.warning("ignoring unreadable LLM cache entry %s: %s", storage_key, exc)
            return None
        return LLMResponse(
            text=entry.response.text,
            stop_reason=entry.response.stop_reason,
            usage=entry.usage,
            cache_key="",
            from_cache=True,
        )

    def _store(self, storage_key: str, request: LLMRequest, response: LLMResponse) -> None:
        entry = LLMCacheEntry(
            request=request.model_dump(mode="json"),
            response=CachedReply(text=response.text, stop_reason=response.stop_reason),
            usage=response.usage,
            created_at=datetime.now(UTC).isoformat(),
            tool_version=self._tool_version,
        )
        self._storage.write_bytes(storage_key, canonical_json(entry.model_dump(mode="json")))

    def _emit(
        self,
        request: LLMRequest,
        key: str,
        usage: LLMUsage,
        *,
        from_cache: bool,
        cost: float | None,
        total: float | None = None,
    ) -> None:
        if self._events is None:
            return
        payload = LLMCostPayload(
            provider=request.provider,
            model=request.model,
            family=request.family,
            role=request.role,
            tier=int(request.tier),
            cache_key=key,
            from_cache=from_cache,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cost_usd=cost,
            total_cost_usd=self._spent if total is None else total,
            budget_usd=self.budget_usd,
        )
        self._events.publish(new_event(LLMCostEvent, payload))


class CachedReply(Record):
    """The response part of a cache entry."""

    text: str
    stop_reason: str | None = None


class LLMCacheEntry(Record):
    """One ``cache/llm/<key>.json`` file (``docs/09`` §4). Contains no credentials."""

    request: dict[str, JsonValue]
    response: CachedReply
    usage: LLMUsage
    created_at: str
    tool_version: str
