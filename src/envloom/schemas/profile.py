"""Target profiles used for offline calibration (``docs/02`` §4.5, ``docs/13`` §1)."""

from pydantic import Field, JsonValue

from envloom.schemas._base import Record, VersionedRecord

__all__ = ["PriceTier", "Pricing", "ProfileLimits", "TargetProfile"]


class ProfileLimits(Record):
    """Per-rollout limits."""

    max_steps: int | None = Field(default=None, ge=1)
    timeout_s: int = Field(default=3600, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)


class PriceTier(Record):
    """Price per million tokens above a prompt-size threshold (e.g. long-context pricing)."""

    above_prompt_tokens: int = Field(ge=0)
    input_per_mtok: float = Field(ge=0.0)
    output_per_mtok: float = Field(ge=0.0)


class Pricing(Record):
    """Token pricing used by cost dry-runs. ``None`` means unknown (dry-runs warn)."""

    input_per_mtok: float | None = Field(default=None, ge=0.0)
    output_per_mtok: float | None = Field(default=None, ge=0.0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0.0)
    tiers: list[PriceTier] = Field(default_factory=list)


class TargetProfile(VersionedRecord):
    """A model + harness + endpoint combination used for offline rollouts.

    ``sampling`` is passed through to the provider only if set; some providers reject sampling
    parameters entirely (``docs/09`` §4).
    """

    profile_id: str
    agent: str
    model: str
    provider: str
    endpoint: str | None = None
    limits: ProfileLimits = Field(default_factory=ProfileLimits)
    sampling: dict[str, JsonValue] | None = None
    pricing: Pricing = Field(default_factory=Pricing)
