from pathlib import Path

import pytest

from envloom.errors import ConfigError
from envloom.reports import default_price_table, load_price_table, token_cost_usd
from envloom.reports.pricing import price_is_known, resolve_pricing
from envloom.schemas.profile import PriceTier, Pricing, TargetProfile


def _profile(model: str, provider: str = "openrouter", **pricing: float) -> TargetProfile:
    return TargetProfile(
        profile_id=f"{model}@mini-swe-agent",
        agent="mini-swe-agent",
        model=model,
        provider=provider,
        pricing=Pricing(**pricing),
    )


def test_default_table_is_dated_and_sourced() -> None:
    table = default_price_table()
    assert table.as_of == "2026-11-30"
    assert table.models, "packaged table is empty"
    for key, entry in table.models.items():
        assert entry.as_of and entry.source, key
        assert price_is_known(entry), key
    q = table.lookup("qwen/qwen3.8-27b")
    assert q is not None
    assert (q.input_per_mtok, q.output_per_mtok) == (0.06, 1.96)


def test_provider_specific_rows_take_precedence() -> None:
    table = default_price_table()
    groq = table.lookup("qwen/qwen3.8-27b", "groq")
    assert groq is not None
    assert groq.input_per_mtok == 0.80
    other = table.lookup("qwen/qwen3.8-27b", "openrouter")
    assert other is not None
    assert other.input_per_mtok == 0.06
    assert table.lookup("no/such-model") is None


def test_token_cost_basic_tier_and_cache() -> None:
    p = Pricing(
        input_per_mtok=1.0,
        output_per_mtok=2.0,
        cache_read_per_mtok=0.1,
        tiers=[PriceTier(above_prompt_tokens=100, input_per_mtok=10.0, output_per_mtok=20.0)],
    )
    assert token_cost_usd(p, input_tokens=1e6, output_tokens=1e6) == pytest.approx(3.0)
    assert token_cost_usd(
        p, input_tokens=1e6, output_tokens=0, prompt_tokens_per_call=101
    ) == pytest.approx(10.0)
    assert token_cost_usd(
        p, input_tokens=1e6, output_tokens=0, prompt_tokens_per_call=100
    ) == pytest.approx(1.0)
    assert token_cost_usd(
        p, input_tokens=1e6, output_tokens=0, cached_input_tokens=5e5
    ) == pytest.approx(0.55)
    # without a cache price, cached tokens cost the input price
    q = Pricing(input_per_mtok=1.0, output_per_mtok=2.0)
    assert token_cost_usd(q, input_tokens=1e6, output_tokens=0, cached_input_tokens=1e6) == 1.0
    assert token_cost_usd(Pricing(), input_tokens=1, output_tokens=1) is None


def test_haiku_long_prompt_tier() -> None:
    haiku = default_price_table().lookup("anthropic/claude-haiku-5.5")
    assert haiku is not None
    short = token_cost_usd(haiku, input_tokens=1e6, output_tokens=0, prompt_tokens_per_call=5e4)
    long = token_cost_usd(haiku, input_tokens=1e6, output_tokens=0, prompt_tokens_per_call=2e5)
    assert short == pytest.approx(0.10)
    assert long == pytest.approx(0.50)


def test_resolve_pricing_profile_wins() -> None:
    table = default_price_table()
    own = resolve_pricing(
        _profile("qwen/qwen3-14b", input_per_mtok=9.0, output_per_mtok=9.0), table
    )
    assert own is not None
    assert own.input_per_mtok == 9.0
    from_table = resolve_pricing(_profile("qwen/qwen3-14b"), table)
    assert from_table is not None
    assert from_table.input_per_mtok == 0.12
    assert resolve_pricing(_profile("unknown/model"), table) is None


def test_override_file_merges_or_replaces(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "as_of: '2027-01-01'\nmodels:\n  my/model: {input_per_mtok: 1, output_per_mtok: 2}\n"
        "  qwen/qwen3-14b: {input_per_mtok: 5, output_per_mtok: 5}\n"
    )
    merged = load_price_table(f)
    assert merged.as_of == "2027-01-01"
    assert merged.lookup("my/model") is not None
    entry = merged.lookup("qwen/qwen3-14b")
    assert entry is not None
    assert entry.input_per_mtok == 5
    assert merged.lookup("qwen/qwen3.8-27b") is not None
    replaced = load_price_table(f, replace=True)
    assert set(replaced.models) == {"my/model", "qwen/qwen3-14b"}


@pytest.mark.parametrize(
    "content", ["- a\n- b\n", "models: {x: {input_per_mtok: -1}}\n", "a: [unclosed\n"]
)
def test_invalid_price_files(tmp_path: Path, content: str) -> None:
    f = tmp_path / "bad.yaml"
    f.write_text(content)
    with pytest.raises(ConfigError):
        load_price_table(f)


def test_missing_price_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_price_table(tmp_path / "missing.yaml")
