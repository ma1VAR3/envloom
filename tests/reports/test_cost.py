from pathlib import Path

import pytest

from envloom.config import EnvloomConfig
from envloom.errors import BudgetExceededError, ConfigError
from envloom.reports import (
    CostEstimate,
    PricingRunnerCostEstimator,
    build_cost_estimate,
    default_cost_assumptions,
    default_price_table,
    enforce_budget,
    estimate_build_llm,
    estimate_cost,
    estimate_rollouts,
    load_cost_assumptions,
    load_target_profile,
)
from envloom.reports.cost import CostLine, per_rollout_cost_usd
from envloom.runner.base import RunRequest
from envloom.schemas.profile import Pricing, TargetProfile
from tests.reports.golden import assert_golden

PRICES = default_price_table()
ASSUMPTIONS = default_cost_assumptions()


def _profile(model: str = "qwen/qwen3.8-27b") -> TargetProfile:
    return TargetProfile(
        profile_id="proxy@mini-swe-agent",
        agent="mini-swe-agent",
        model=model,
        provider="openrouter",
    )


def test_high_end_matches_spike_planning_estimate() -> None:
    # S3: 1.5M input + 25K output on Qwen3.8-27B via OpenRouter ~ $0.14 per rollout.
    pricing = PRICES.lookup("qwen/qwen3.8-27b")
    assert pricing is not None
    per = per_rollout_cost_usd(pricing, ASSUMPTIONS.rollout_tokens.for_model("qwen/qwen3.8-27b"))
    assert per is not None
    low, high = per
    assert high == pytest.approx(0.139, abs=1e-3)
    assert 0.005 < low < high
    assert per_rollout_cost_usd(Pricing(), ASSUMPTIONS.rollout_tokens.default) is None


def test_per_model_override_falls_back_to_default_high() -> None:
    haiku = ASSUMPTIONS.rollout_tokens.for_model("anthropic/claude-haiku-5.5")
    assert haiku.low.input_tokens == 22000
    assert haiku.high == ASSUMPTIONS.rollout_tokens.default.high
    assert ASSUMPTIONS.rollout_tokens.for_model("x/y") == ASSUMPTIONS.rollout_tokens.default


def test_estimate_rollouts_scales_linearly() -> None:
    one = estimate_rollouts(_profile(), 1, 1, prices=PRICES, assumptions=ASSUMPTIONS)
    many = estimate_rollouts(_profile(), 25, 4, prices=PRICES, assumptions=ASSUMPTIONS)
    assert many.quantity == 100
    assert one.low_usd is not None and one.high_usd is not None
    assert many.low_usd == pytest.approx(100 * one.low_usd)
    assert many.high_usd == pytest.approx(100 * one.high_usd)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_rollouts(_profile(), -1, 1, prices=PRICES, assumptions=ASSUMPTIONS)


def test_unknown_model_gives_warning_not_zero() -> None:
    line = estimate_rollouts(_profile("x/unknown"), 2, 2, prices=PRICES, assumptions=ASSUMPTIONS)
    assert line.low_usd is None
    est = build_cost_estimate([line], prices=PRICES, assumptions=ASSUMPTIONS, budget_usd=1.0)
    assert not est.complete
    assert "x/unknown" in est.warnings[0]
    assert "unknown" in est.to_markdown()


def test_build_llm_roles_and_toggles() -> None:
    lines = estimate_build_llm(100, "bugfix", prices=PRICES, assumptions=ASSUMPTIONS)
    assert [ln.model for ln in lines] == [
        "anthropic/claude-haiku-5.5",
        "qwen/qwen3.8-27b",
        "anthropic/claude-sonnet-5.5",
    ]
    naturalize = lines[2]
    # 100 units x 1 call x (3000 in x $2 + 1000 out x $10) / 1M = $1.60
    assert naturalize.low_usd == pytest.approx(1.60)
    assert naturalize.high_usd == pytest.approx(3.20)
    assert estimate_build_llm(100, "testwrite", prices=PRICES, assumptions=ASSUMPTIONS) == []

    cfg = EnvloomConfig.model_validate(
        {
            "families": {
                "bugfix": {
                    "enabled": True,
                    "llm": {
                        "naturalize": {"enabled": False},
                        "grounding_judges": {"model": "qwen/qwen3-14b"},
                    },
                }
            }
        }
    )
    toggled = estimate_build_llm(100, "bugfix", prices=PRICES, assumptions=ASSUMPTIONS, config=cfg)
    assert [ln.model for ln in toggled] == ["qwen/qwen3-14b", "qwen/qwen3-14b"]
    off = EnvloomConfig.model_validate({"families": {"bugfix": {"enabled": False}}})
    assert (
        estimate_build_llm(10, "bugfix", prices=PRICES, assumptions=ASSUMPTIONS, config=off) == []
    )
    with pytest.raises(ValueError, match="non-negative"):
        estimate_build_llm(-1, "bugfix", prices=PRICES, assumptions=ASSUMPTIONS)


def _line(low: float, high: float, category: str = "rollouts") -> CostLine:
    return CostLine.model_validate(
        {
            "category": category,
            "label": "x",
            "model": "m",
            "quantity": 1,
            "unit": "rollouts",
            "low_usd": low,
            "high_usd": high,
        }
    )


@pytest.mark.parametrize(
    ("low", "high", "status"), [(1.0, 5.0, "under"), (1.0, 20.0, "at_risk"), (11.0, 20.0, "over")]
)
def test_budget_statuses(low: float, high: float, status: str) -> None:
    est = build_cost_estimate(
        [_line(low, high)], prices=PRICES, assumptions=ASSUMPTIONS, budget_usd=10.0
    )
    assert est.budgets[0].status == status
    assert est.over_budget is (status != "under")
    if status == "under":
        enforce_budget(est)
    else:
        with pytest.raises(BudgetExceededError, match="--force"):
            enforce_budget(est)
        enforce_budget(est, force=True)


def test_llm_budget_applies_only_to_build_lines() -> None:
    lines = [_line(100.0, 100.0), _line(1.0, 2.0, "build_llm")]
    est = build_cost_estimate(lines, prices=PRICES, assumptions=ASSUMPTIONS, llm_budget_usd=10.0)
    assert [(b.name, b.status, b.high_usd) for b in est.budgets] == [
        ("llm.budget_usd", "under", 2.0)
    ]
    # no build-time lines: no llm budget check
    est2 = build_cost_estimate(
        lines[:1], prices=PRICES, assumptions=ASSUMPTIONS, llm_budget_usd=10.0
    )
    assert est2.budgets == []


def test_estimate_cost_end_to_end_golden() -> None:
    est = estimate_cost(
        profile=_profile(),
        n_tasks=50,
        rollouts_per_task=4,
        n_units=200,
        families=["bugfix"],
        budget_usd=20.0,
    )
    assert est.complete
    assert [b.name for b in est.budgets] == ["llm.budget_usd", "budget"]
    assert est.budgets[0].status == "under"  # default llm.budget_usd = 10
    assert est.budgets[1].status == "at_risk"
    assert est.total_high_usd == pytest.approx(sum(ln.high_usd or 0 for ln in est.lines))
    assert CostEstimate.model_validate_json(est.to_json()) == est
    assert_golden("cost.md", est.to_markdown())


def test_estimate_cost_empty_plan() -> None:
    est = estimate_cost()
    assert est.lines == []
    assert est.total_high_usd == 0.0
    assert est.budgets == []


def test_runner_estimator() -> None:
    estimator = PricingRunnerCostEstimator()
    base = {"task_dir": Path("tasks/t"), "policy_version": "p"}
    assert estimator.estimate_cost_usd(RunRequest(agent="oracle", **base)) == (0.0, 0.0)
    assert estimator.estimate_cost_usd(RunRequest(agent=_profile("x/unknown"), **base)) is None
    one = estimator.estimate_cost_usd(RunRequest(agent=_profile(), n=1, **base))
    four = estimator.estimate_cost_usd(RunRequest(agent=_profile(), n=4, **base))
    assert one is not None and four is not None
    assert four[1] == pytest.approx(4 * one[1])
    zero_price = TargetProfile(
        profile_id="free",
        agent="a",
        model="x/unknown",
        provider="p",
        pricing=Pricing(input_per_mtok=0.0, output_per_mtok=0.0),
    )
    assert estimator.estimate_cost_usd(RunRequest(agent=zero_price, **base)) == (0.0, 0.0)


def test_assumptions_override(tmp_path: Path) -> None:
    f = tmp_path / "a.yaml"
    f.write_text(
        "as_of: '2027-01-01'\n"
        "rollout_tokens:\n  default:\n    high: {steps: 10, input_tokens: 100, output_tokens: 10}\n"
        "build_llm:\n  bugfix: []\n"
    )
    a = load_cost_assumptions(f)
    assert a.as_of == "2027-01-01"
    assert a.rollout_tokens.default.high.input_tokens == 100
    assert a.rollout_tokens.default.low == ASSUMPTIONS.rollout_tokens.default.low  # merged
    assert a.build_llm["bugfix"] == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("rollout_tokens: {default: {low: {steps: 0}}}\n")
    with pytest.raises(ConfigError):
        load_cost_assumptions(bad)
    with pytest.raises(ConfigError, match="mapping"):
        load_cost_assumptions(_write(tmp_path / "list.yaml", "- 1\n"))


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_load_target_profile(tmp_path: Path) -> None:
    f = _write(
        tmp_path / "p.yaml",
        "profile_id: q@m\nagent: mini-swe-agent\nmodel: qwen/qwen3-14b\nprovider: openrouter\n",
    )
    assert load_target_profile(f).model == "qwen/qwen3-14b"
    with pytest.raises(ConfigError, match="invalid target profile"):
        load_target_profile(_write(tmp_path / "bad.yaml", "profile_id: x\n"))


def test_estimate_plan_calibrate_time_and_history() -> None:
    from envloom.reports import CostHistory, estimate_plan

    profile = _profile()
    est = estimate_plan(
        "calibrate",
        profile=profile,
        n_tasks=10,
        rollouts_per_task=4,
        families=["bugfix"],
        rollout_parallelism=4,
        materialize_parallelism=2,
        budget_usd=50.0,
    )
    assert [ln.category for ln in est.lines] == ["materialize", "rollouts"]
    mat, roll = est.lines
    assert mat.low_usd == 0.0 and mat.container_s_low == 10 * 30 and mat.container_s_high == 6000
    # 40 rollouts x (14 steps x 5 s + 60 s) and x (50 x 20 + 60), capped by the 3600 s timeout.
    assert roll.container_s_low == 40 * 130 and roll.container_s_high == 40 * 1060
    assert est.wall_hours_low == (300 / 2 + 5200 / 4) / 3600
    assert est.container_hours_high == (6000 + 42400) / 3600
    history = CostHistory(
        rollout_cost_usd=[0.01, 0.02, 0.03, 0.04, 0.05],
        rollout_wall_s=[100.0] * 5,
        materialize_s={"bugfix": [10.0] * 5},
    )
    est2 = estimate_plan(
        "calibrate",
        profile=profile,
        n_tasks=10,
        rollouts_per_task=4,
        families=["bugfix"],
        history=history,
    )
    mat2, roll2 = est2.lines
    assert roll2.low_usd == pytest.approx(40 * 0.02) and roll2.high_usd == pytest.approx(40 * 0.046)
    assert "measured" in roll2.note and roll2.container_s_low == 4000
    assert mat2.container_s_low == 100 and "measured n=5" in mat2.note
    # Too few samples: the assumptions apply.
    few = CostHistory(rollout_cost_usd=[0.01])
    assert (
        "measured"
        not in estimate_plan(
            "calibrate", profile=profile, n_tasks=1, rollouts_per_task=1, history=few
        )
        .lines[1]
        .note
    )


def test_estimate_plan_kinds() -> None:
    from envloom.reports import estimate_plan

    with pytest.raises(ValueError, match="profile"):
        estimate_plan("calibrate", n_tasks=1, rollouts_per_task=1)
    session = estimate_plan("session", n_tasks=20, profile=_profile(), rollouts_per_task=8)
    assert (
        session.lines[1].label.startswith("trainer rollouts") and session.lines[1].quantity == 160
    )
    assets = estimate_plan("assets", n_units=100, families=["bugfix"])
    assert {ln.category for ln in assets.lines} == {
        "build_llm"
    } and assets.container_hours_high == 0
