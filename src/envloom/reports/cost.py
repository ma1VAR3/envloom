"""Cost dry-run v0 (``docs/11`` §4, ``docs/13`` §2, D-15).

Estimates are ranges. Rollout cost = rollouts x tokens per rollout (low/high from
``cost_defaults.yaml``) x profile prices; build-time LLM cost = candidate units x calls per unit x
tokens per call x prices, per family and role (``docs/10``). Budgets are checked against the
**upper** estimate, so commands that enforce a budget refuse to start when the high end exceeds it.
"""

from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AwareDatetime, Field, ValidationError

from envloom.config.loading import deep_merge
from envloom.config.models import EnvloomConfig
from envloom.errors import BudgetExceededError, ConfigError
from envloom.reports._markdown import Cell, fmt_usd, table
from envloom.reports.base import Report
from envloom.reports.pricing import PriceTable, default_price_table, resolve_pricing, token_cost_usd
from envloom.runner.base import RunRequest
from envloom.schemas._base import Probability, Record, VersionedRecord
from envloom.schemas.profile import Pricing, TargetProfile

__all__ = [
    "BudgetCheck",
    "BuildLLMRole",
    "CostAssumptions",
    "CostEstimate",
    "CostLine",
    "PricingRunnerCostEstimator",
    "RolloutTokenModel",
    "RolloutTokenRange",
    "TokenEstimate",
    "build_cost_estimate",
    "default_cost_assumptions",
    "enforce_budget",
    "estimate_build_llm",
    "estimate_cost",
    "estimate_rollouts",
    "load_cost_assumptions",
    "load_target_profile",
    "per_rollout_cost_usd",
]

DEFAULT_ASSUMPTIONS_RESOURCE = "cost_defaults.yaml"

CostCategory = Literal["rollouts", "build_llm"]


class TokenEstimate(Record):
    """Tokens used by one agent rollout."""

    steps: int = Field(ge=1)
    input_tokens: float = Field(ge=0)
    output_tokens: float = Field(ge=0)
    cached_input_fraction: Probability = 0.0

    @property
    def prompt_tokens_per_call(self) -> float:
        """Average prompt size per step; selects long-prompt price tiers."""
        return self.input_tokens / self.steps


class RolloutTokenRange(Record):
    """Low and high token usage per rollout."""

    low: TokenEstimate
    high: TokenEstimate


class PartialTokenRange(Record):
    """A per-model override of one or both ends of the range."""

    low: TokenEstimate | None = None
    high: TokenEstimate | None = None


class RolloutTokenModel(Record):
    """Tokens per rollout: a default range plus per-model overrides."""

    default: RolloutTokenRange
    per_model: dict[str, PartialTokenRange] = Field(default_factory=dict)

    def for_model(self, model: str) -> RolloutTokenRange:
        """The range for ``model``, falling back to the default for missing ends."""
        override = self.per_model.get(model)
        if override is None:
            return self.default
        return RolloutTokenRange(
            low=override.low or self.default.low, high=override.high or self.default.high
        )


class BuildLLMRole(Record):
    """Expected LLM calls of one build-time role per candidate unit."""

    role: str
    tier: int = Field(ge=0, le=3)
    model: str
    provider: str | None = None
    unit_fraction: Probability = 1.0
    """Share of candidate units that need this role (e.g. only hidden-only units are grounded)."""
    calls_low: float = Field(ge=0)
    calls_high: float = Field(ge=0)
    input_tokens: float = Field(ge=0)
    output_tokens: float = Field(ge=0)


class CostAssumptions(VersionedRecord):
    """Token assumptions of the cost dry-run (``cost_defaults.yaml``)."""

    as_of: str | None = None
    source: str | None = None
    rollout_tokens: RolloutTokenModel
    build_llm: dict[str, list[BuildLLMRole]] = Field(default_factory=dict)


def _read_yaml(path_or_text: Path | str, origin: str) -> dict[str, Any]:
    try:
        text = (
            path_or_text.read_text(encoding="utf-8")
            if isinstance(path_or_text, Path)
            else path_or_text
        )
        data = yaml.safe_load(text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {origin}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{origin} must contain a mapping at the top level")
    return data


def _default_assumptions_raw() -> dict[str, Any]:
    text = (
        resources.files("envloom.reports").joinpath(DEFAULT_ASSUMPTIONS_RESOURCE).read_text("utf-8")
    )
    return _read_yaml(text, f"envloom.reports/{DEFAULT_ASSUMPTIONS_RESOURCE}")


def _validate_assumptions(data: Mapping[str, Any], origin: str) -> CostAssumptions:
    try:
        return CostAssumptions.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid cost assumptions {origin}: {exc}") from exc


def default_cost_assumptions() -> CostAssumptions:
    """The packaged default assumptions (spike S3 measurements and planning values)."""
    return _validate_assumptions(_default_assumptions_raw(), DEFAULT_ASSUMPTIONS_RESOURCE)


def load_cost_assumptions(path: Path | None = None) -> CostAssumptions:
    """Packaged defaults deep-merged with ``path`` (mappings merge, lists replace).

    Raises:
        ConfigError: If the file cannot be read or the result is invalid.
    """
    raw = _default_assumptions_raw()
    if path is not None:
        raw = deep_merge(raw, _read_yaml(path, str(path)))
    return _validate_assumptions(raw, str(path) if path else DEFAULT_ASSUMPTIONS_RESOURCE)


def load_target_profile(path: Path) -> TargetProfile:
    """Load a target profile from a YAML or JSON file (``docs/12``, ``profiles/*.yaml``).

    Raises:
        ConfigError: If the file cannot be read or is not a valid profile.
    """
    data = _read_yaml(path, str(path))
    try:
        return TargetProfile.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid target profile {path}: {exc}") from exc


class CostLine(Record):
    """One line of an estimate. ``None`` costs mean the model's prices are unknown."""

    category: CostCategory
    label: str
    model: str
    quantity: float = Field(ge=0)
    unit: str
    low_usd: float | None
    high_usd: float | None
    note: str = ""


class BudgetCheck(Record):
    """A budget compared with the estimate of the lines it applies to."""

    name: str
    limit_usd: float = Field(ge=0)
    applies_to: list[CostCategory]
    low_usd: float
    high_usd: float
    status: Literal["under", "at_risk", "over"]
    """``under``: high <= limit; ``at_risk``: low <= limit < high; ``over``: low > limit."""

    @property
    def exceeded(self) -> bool:
        """Whether the upper estimate exceeds the limit (commands refuse unless forced)."""
        return self.status != "under"


class CostEstimate(Report):
    """A cost dry-run: lines, totals and budget checks."""

    report_type: Literal["cost"] = "cost"
    lines: list[CostLine]
    total_low_usd: float
    total_high_usd: float
    complete: bool
    """False if any line has unknown prices (totals then exclude it)."""
    budgets: list[BudgetCheck]
    warnings: list[str]
    pricing_as_of: str | None
    pricing_source: str | None
    assumptions_as_of: str | None

    @property
    def over_budget(self) -> bool:
        """Whether any budget's upper estimate is exceeded."""
        return any(b.exceeded for b in self.budgets)

    def to_markdown(self) -> str:
        """Render the estimate as Markdown."""
        out = ["# Cost estimate (dry run)\n\n"]
        rows: list[list[Cell]] = [
            [
                ln.category,
                ln.label,
                ln.model,
                f"{_num(ln.quantity)} {ln.unit}",
                fmt_usd(ln.low_usd),
                fmt_usd(ln.high_usd),
                ln.note or None,
            ]
            for ln in self.lines
        ]
        rows.append(
            [
                "**total**",
                None,
                None,
                None,
                fmt_usd(self.total_low_usd),
                fmt_usd(self.total_high_usd),
                None if self.complete else "excludes lines with unknown prices",
            ]
        )
        out.append(table(["Category", "Item", "Model", "Quantity", "Low", "High", "Note"], rows))
        if self.budgets:
            out.append("\n## Budgets\n\n")
            for b in self.budgets:
                verdict = {
                    "under": "UNDER budget",
                    "at_risk": "OVER budget at the upper estimate",
                    "over": "OVER budget",
                }[b.status]
                out.append(
                    f"- **{b.name}** ({', '.join(b.applies_to)}): {fmt_usd(b.low_usd)}-"
                    f"{fmt_usd(b.high_usd)} vs limit {fmt_usd(b.limit_usd)} → **{verdict}**\n"
                )
        if self.warnings:
            out.append("\n## Warnings\n\n")
            out.extend(f"- {w}\n" for w in self.warnings)
        out.append(
            f"\nPrices as of {self.pricing_as_of or 'unknown'} "
            f"({self.pricing_source or 'unknown'}); "
            "**(verify)** before spending. Token assumptions as of "
            f"{self.assumptions_as_of or 'unknown'}.\n"
        )
        out.append(self._footer())
        return "".join(out)


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def per_rollout_cost_usd(pricing: Pricing, tokens: RolloutTokenRange) -> tuple[float, float] | None:
    """(low, high) dollar cost of one rollout, or ``None`` if prices are unknown."""
    ends = []
    for est in (tokens.low, tokens.high):
        cost = token_cost_usd(
            pricing,
            input_tokens=est.input_tokens,
            output_tokens=est.output_tokens,
            cached_input_tokens=est.input_tokens * est.cached_input_fraction,
            prompt_tokens_per_call=est.prompt_tokens_per_call,
        )
        if cost is None:
            return None
        ends.append(cost)
    return ends[0], ends[1]


def estimate_rollouts(
    profile: TargetProfile,
    n_tasks: int,
    rollouts_per_task: int,
    *,
    prices: PriceTable,
    assumptions: CostAssumptions,
    label: str = "agent rollouts",
) -> CostLine:
    """Cost of ``n_tasks x rollouts_per_task`` rollouts of ``profile`` (calibration or batch)."""
    if n_tasks < 0 or rollouts_per_task < 0:
        raise ValueError("n_tasks and rollouts_per_task must be non-negative")
    n = n_tasks * rollouts_per_task
    pricing = resolve_pricing(profile, prices)
    per = (
        per_rollout_cost_usd(pricing, assumptions.rollout_tokens.for_model(profile.model))
        if pricing
        else None
    )
    note = f"{n_tasks} tasks x {rollouts_per_task} rollouts"
    if per is not None:
        note += f"; {fmt_usd(per[0])}-{fmt_usd(per[1])} per rollout"
    return CostLine(
        category="rollouts",
        label=f"{label} ({profile.profile_id})",
        model=profile.model,
        quantity=n,
        unit="rollouts",
        low_usd=per[0] * n if per else None,
        high_usd=per[1] * n if per else None,
        note=note,
    )


def _role_config(config: EnvloomConfig | None, family: str, role: str) -> Mapping[str, Any]:
    if config is None:
        return {}
    fam = config.families.get(family, {})
    llm = fam.get("llm") if isinstance(fam, dict) else None
    entry = llm.get(role) if isinstance(llm, dict) else None
    return entry if isinstance(entry, dict) else {}


def estimate_build_llm(
    n_units: int,
    family: str,
    *,
    prices: PriceTable,
    assumptions: CostAssumptions,
    config: EnvloomConfig | None = None,
) -> list[CostLine]:
    """Build-time LLM cost of generating ``n_units`` candidate units of ``family``.

    A role is skipped when ``families.<family>.llm.<role>.enabled`` is false in ``config``, and
    ``families.<family>.llm.<role>.model`` (a string) replaces the assumed model.
    """
    if n_units < 0:
        raise ValueError("n_units must be non-negative")
    family_cfg = config.families.get(family, {}) if config is not None else {}
    if isinstance(family_cfg, dict) and family_cfg.get("enabled") is False:
        return []
    lines = []
    for role in assumptions.build_llm.get(family, []):
        cfg = _role_config(config, family, role.role)
        if cfg.get("enabled") is False:
            continue
        model = cfg["model"] if isinstance(cfg.get("model"), str) else role.model
        pricing = prices.lookup(model, role.provider)
        units = n_units * role.unit_fraction
        ends: list[float | None] = []
        for calls in (role.calls_low, role.calls_high):
            n_calls = units * calls
            ends.append(
                token_cost_usd(
                    pricing,
                    input_tokens=n_calls * role.input_tokens,
                    output_tokens=n_calls * role.output_tokens,
                    prompt_tokens_per_call=role.input_tokens,
                )
                if pricing
                else None
            )
        lines.append(
            CostLine(
                category="build_llm",
                label=f"{family}: {role.role} (tier {role.tier})",
                model=model,
                quantity=n_units,
                unit="units",
                low_usd=ends[0],
                high_usd=ends[1],
                note=(
                    f"{role.unit_fraction:g} of units x "
                    f"{role.calls_low:g}-{role.calls_high:g} calls x "
                    f"{role.input_tokens:g}/{role.output_tokens:g} tokens in/out"
                ),
            )
        )
    return lines


def _check(
    name: str, limit: float, applies_to: list[CostCategory], lines: Sequence[CostLine]
) -> BudgetCheck:
    relevant = [ln for ln in lines if ln.category in applies_to]
    low = sum(ln.low_usd or 0.0 for ln in relevant)
    high = sum(ln.high_usd or 0.0 for ln in relevant)
    status: Literal["under", "at_risk", "over"] = (
        "over" if low > limit else "at_risk" if high > limit else "under"
    )
    return BudgetCheck(
        name=name, limit_usd=limit, applies_to=applies_to, low_usd=low, high_usd=high, status=status
    )


def build_cost_estimate(
    lines: Sequence[CostLine],
    *,
    prices: PriceTable,
    assumptions: CostAssumptions,
    llm_budget_usd: float | None = None,
    budget_usd: float | None = None,
    generated_at: AwareDatetime | None = None,
) -> CostEstimate:
    """Combine lines into an estimate with totals and budget checks.

    ``llm_budget_usd`` (``llm.budget_usd``) caps build-time LLM lines only (``docs/10`` §2);
    ``budget_usd`` (the user's budget) caps the total.
    """
    warnings = [
        f"unknown prices for model '{ln.model}' ({ln.label}); add it to a price table "
        "(--pricing) or set pricing in the profile"
        for ln in lines
        if ln.low_usd is None or ln.high_usd is None
    ]
    budgets = []
    if llm_budget_usd is not None and any(ln.category == "build_llm" for ln in lines):
        budgets.append(_check("llm.budget_usd", llm_budget_usd, ["build_llm"], lines))
    if budget_usd is not None:
        budgets.append(_check("budget", budget_usd, ["rollouts", "build_llm"], lines))
    return CostEstimate(
        generated_at=generated_at,
        lines=list(lines),
        total_low_usd=sum(ln.low_usd or 0.0 for ln in lines),
        total_high_usd=sum(ln.high_usd or 0.0 for ln in lines),
        complete=not warnings,
        budgets=budgets,
        warnings=sorted(set(warnings)),
        pricing_as_of=prices.as_of,
        pricing_source=prices.source,
        assumptions_as_of=assumptions.as_of,
    )


def estimate_cost(
    *,
    profile: TargetProfile | None = None,
    n_tasks: int = 0,
    rollouts_per_task: int = 0,
    n_units: int = 0,
    families: Sequence[str] = (),
    config: EnvloomConfig | None = None,
    budget_usd: float | None = None,
    prices: PriceTable | None = None,
    assumptions: CostAssumptions | None = None,
    generated_at: AwareDatetime | None = None,
) -> CostEstimate:
    """One-call dry run: rollouts of ``profile`` plus build-time LLM use for ``families``.

    Args:
        profile: Target profile for calibration or batch-generation rollouts (optional).
        n_tasks: Tasks to run.
        rollouts_per_task: Rollouts per task.
        n_units: Candidate units to build per family (build-time LLM cost).
        families: Families whose build-time LLM roles to include.
        config: Effective config; supplies ``llm.budget_usd`` and per-role toggles. Defaults
            to the built-in defaults.
        budget_usd: The user's total budget, if any.
        prices: Price table; defaults to the packaged one.
        assumptions: Token assumptions; default to the packaged ones.
        generated_at: Timestamp to embed (omitted by default for deterministic output).
    """
    cfg = config or EnvloomConfig()
    prices = prices or default_price_table()
    assumptions = assumptions or default_cost_assumptions()
    lines: list[CostLine] = []
    if profile is not None and n_tasks * rollouts_per_task > 0:
        lines.append(
            estimate_rollouts(
                profile, n_tasks, rollouts_per_task, prices=prices, assumptions=assumptions
            )
        )
    if n_units > 0:
        for family in sorted(set(families)):
            lines.extend(
                estimate_build_llm(
                    n_units, family, prices=prices, assumptions=assumptions, config=cfg
                )
            )
    return build_cost_estimate(
        lines,
        prices=prices,
        assumptions=assumptions,
        llm_budget_usd=cfg.llm.budget_usd,
        budget_usd=budget_usd,
        generated_at=generated_at,
    )


def enforce_budget(estimate: CostEstimate, *, force: bool = False) -> None:
    """Refuse to start when an upper estimate exceeds a budget (``docs/11`` §4).

    Raises:
        BudgetExceededError: If a budget is exceeded and ``force`` is false.
    """
    exceeded = [b for b in estimate.budgets if b.exceeded]
    if exceeded and not force:
        details = "; ".join(
            f"{b.name}: up to {fmt_usd(b.high_usd)} > {fmt_usd(b.limit_usd)}" for b in exceeded
        )
        raise BudgetExceededError(
            f"estimated cost exceeds the budget ({details}). Reduce the plan, raise the budget, "
            "or pass --force."
        )


class PricingRunnerCostEstimator:
    """Backs :meth:`envloom.runner.Runner.estimate_cost_usd` with a price table.

    Built-in agents (``oracle``, ``nop``) cost nothing; unknown prices give ``None``.
    """

    def __init__(
        self, prices: PriceTable | None = None, assumptions: CostAssumptions | None = None
    ) -> None:
        self._prices = prices or default_price_table()
        self._assumptions = assumptions or default_cost_assumptions()

    def estimate_cost_usd(self, request: RunRequest) -> tuple[float, float] | None:
        """(low, high) dollar cost of running ``request``."""
        if isinstance(request.agent, str):
            return (0.0, 0.0)
        pricing = resolve_pricing(request.agent, self._prices)
        if pricing is None:
            return None
        per = per_rollout_cost_usd(
            pricing, self._assumptions.rollout_tokens.for_model(request.agent.model)
        )
        if per is None:
            return None
        return per[0] * request.n, per[1] * request.n
