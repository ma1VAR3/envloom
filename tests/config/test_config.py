"""Tests for configuration models and layering (docs/12)."""

from pathlib import Path

import pytest

from envloom.config import EnvloomConfig, deep_merge, load_config
from envloom.errors import ConfigError


def test_defaults_match_spec() -> None:
    cfg = EnvloomConfig()
    assert cfg.seed == 1337
    assert cfg.teacher.band == (0.25, 0.75)
    assert cfg.teacher.group_size == 8
    assert cfg.onboarding.split.visible_ratio == 0.5
    assert cfg.difficulty.priors.theta0_sd == 1.5
    assert cfg.families["detect"] == {"enabled": False}
    assert cfg.llm.cache.mode == "record"
    assert cfg.llm.defaults.provider == "openrouter"
    assert cfg.llm.providers["openrouter"].api_key_env == "OPENROUTER_API_KEY"


def test_deep_merge_merges_mappings_and_replaces_others() -> None:
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    over = {"a": {"y": [3]}, "c": 2}
    assert deep_merge(base, over) == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}
    assert base == {"a": {"x": 1, "y": [1, 2]}, "b": 1}  # inputs untouched


def test_layers_apply_in_order(tmp_path: Path) -> None:
    ws = tmp_path / "ws.yaml"
    ws.write_text("seed: 1\nteacher:\n  group_size: 16\n")
    preset = tmp_path / "preset.yaml"
    preset.write_text("teacher:\n  band: [0.15, 0.85]\n")
    cfg = load_config([ws, preset], overrides={"seed": 9})
    assert cfg.seed == 9
    assert cfg.teacher.group_size == 16
    assert cfg.teacher.band == (0.15, 0.85)


def test_empty_file_is_empty_mapping(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert load_config([empty]) == EnvloomConfig()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("teacher:\n  gruop_size: 8\n", "gruop_size"),
        ("teacher:\n  band: [0.9, 0.1]\n", "low <= high"),
        ("- just\n- a list\n", "mapping"),
        ("seed: [unclosed\n", "cannot read"),
    ],
)
def test_invalid_configs_raise_config_error(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=match):
        load_config([path])
