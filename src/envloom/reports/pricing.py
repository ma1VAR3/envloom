"""Token price tables for cost dry-runs (``docs/11`` §4).

envloom ships a dated default table (``pricing.yaml``, values from spike S3, marked "(verify)").
Users override it with a file of the same shape, and a target profile's own ``pricing`` always
wins over the table. Prices are never fetched live.
"""

from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, ValidationError

from envloom.errors import ConfigError
from envloom.schemas._base import VersionedRecord
from envloom.schemas.profile import Pricing, TargetProfile

__all__ = [
    "DEFAULT_PRICING_RESOURCE",
    "PriceEntry",
    "PriceTable",
    "default_price_table",
    "load_price_table",
    "price_is_known",
    "resolve_pricing",
    "token_cost_usd",
]

DEFAULT_PRICING_RESOURCE = "pricing.yaml"


class PriceEntry(Pricing):
    """Prices of one model plus where and when they were taken from."""

    as_of: str | None = None
    source: str | None = None


class PriceTable(VersionedRecord):
    """Per-model prices.

    Keys are model IDs, or ``<provider>:<model>`` for provider-specific rows.
    """

    as_of: str | None = None
    source: str | None = None
    models: dict[str, PriceEntry] = Field(default_factory=dict)

    def lookup(self, model: str, provider: str | None = None) -> PriceEntry | None:
        """Prices for ``model``: the provider-specific row first, then the bare model ID."""
        if provider is not None and (entry := self.models.get(f"{provider}:{model}")):
            return entry
        return self.models.get(model)

    def merged(self, override: "PriceTable") -> "PriceTable":
        """A new table where rows of ``override`` replace rows of ``self`` (per model)."""
        return PriceTable(
            as_of=override.as_of or self.as_of,
            source=override.source or self.source,
            models=dict(sorted({**self.models, **override.models}.items())),
        )


def _parse(data: Any, origin: str) -> PriceTable:
    if not isinstance(data, Mapping):
        raise ConfigError(f"price table {origin} must contain a mapping at the top level")
    try:
        return PriceTable.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid price table {origin}: {exc}") from exc


def default_price_table() -> PriceTable:
    """The packaged, dated price table (values from spike S3; verify before relying on them)."""
    text = resources.files("envloom.reports").joinpath(DEFAULT_PRICING_RESOURCE).read_text("utf-8")
    return _parse(yaml.safe_load(text), f"envloom.reports/{DEFAULT_PRICING_RESOURCE}")


def load_price_table(path: Path | None = None, *, replace: bool = False) -> PriceTable:
    """Load prices: the packaged defaults, overridden per model by ``path`` if given.

    Args:
        path: A YAML or JSON file shaped like ``pricing.yaml``.
        replace: Use only ``path`` instead of merging it over the defaults.

    Raises:
        ConfigError: If the file cannot be read or is invalid.
    """
    base = default_price_table()
    if path is None:
        return base
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read price table {path}: {exc}") from exc
    override = _parse(data, str(path))
    return override if replace else base.merged(override)


def price_is_known(pricing: Pricing) -> bool:
    """Whether both input and output prices are set."""
    return pricing.input_per_mtok is not None and pricing.output_per_mtok is not None


def resolve_pricing(profile: TargetProfile, table: PriceTable) -> Pricing | None:
    """Prices for a target profile: its own ``pricing`` if complete, else the table row."""
    if price_is_known(profile.pricing):
        return profile.pricing
    return table.lookup(profile.model, profile.provider)


def token_cost_usd(
    pricing: Pricing,
    *,
    input_tokens: float,
    output_tokens: float,
    cached_input_tokens: float = 0.0,
    prompt_tokens_per_call: float | None = None,
) -> float | None:
    """Dollar cost of a token count, or ``None`` if the prices are unknown.

    ``prompt_tokens_per_call`` selects a long-prompt tier (the highest tier whose threshold it
    exceeds). Cached input tokens use ``cache_read_per_mtok`` when set, else the input price.
    """
    if pricing.input_per_mtok is None or pricing.output_per_mtok is None:
        return None
    in_price, out_price = pricing.input_per_mtok, pricing.output_per_mtok
    if prompt_tokens_per_call is not None:
        for tier in sorted(pricing.tiers, key=lambda t: t.above_prompt_tokens):
            if prompt_tokens_per_call > tier.above_prompt_tokens:
                in_price, out_price = tier.input_per_mtok, tier.output_per_mtok
    cached = min(max(cached_input_tokens, 0.0), input_tokens)
    cache_price = (
        pricing.cache_read_per_mtok if pricing.cache_read_per_mtok is not None else in_price
    )
    total = (input_tokens - cached) * in_price + cached * cache_price + output_tokens * out_price
    return total / 1_000_000
