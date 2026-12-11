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
    assert cfg.goal == "general"
    assert cfg.harbor.version == "0.27.0"
    assert cfg.teacher.families_mix is None
    assert cfg.teacher.holdout.min_repos_for_repo_holdout == 5
    assert cfg.resources.local_cache_max_gb == 50
    assert {"bugfix", "testwrite", "reconstruct"} <= set(cfg.families)


def test_backend_defaults_match_spec() -> None:
    backends = EnvloomConfig().backends
    assert backends.storage.kind == "local"
    assert backends.catalog.url == "sqlite:///{workspace}/catalog.sqlite"
    assert (backends.catalog.db_schema, backends.catalog.table_prefix) == (None, "")
    assert backends.sandbox.kind == "harbor"
    assert backends.sandbox.options == {"env": "docker"}
    assert backends.executor.options == {"max_workers": 8}
    assert [s.kind for s in backends.sinks] == ["callback"]


def test_spec_example_keys_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "envloom.yaml"
    path.write_text(
        "goal: codebase_specialization\n"
        "workspace: {path: 's3://bucket/prefix'}\n"
        "backends:\n"
        "  storage: {kind: s3, options: {endpoint_url: 'https://example.invalid', region: auto}}\n"
        "  catalog: {url: 'postgresql://user@host/db', db_schema: ws_a, table_prefix: t_}\n"
        "  sinks: [{kind: callback}, {kind: otel}]\n"
        "teacher: {families_mix: {bugfix: 0.5, testwrite: 0.5}}\n"
    )
    cfg = load_config([path])
    assert cfg.goal == "codebase_specialization"
    assert cfg.backends.storage.options["region"] == "auto"
    assert cfg.backends.catalog.url.startswith("postgresql://")
    assert cfg.teacher.families_mix == {"bugfix": 0.5, "testwrite": 0.5}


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
        ("goal: world_domination\n", "goal"),
        ("teacher:\n  families_mix: {bugfix: 0}\n", "positive total"),
        ("- just\n- a list\n", "mapping"),
        ("seed: [unclosed\n", "cannot read"),
        ("backends:\n  catalog: {url: 'postgresql://u:pw@h/db'}\n", "must not contain a password"),
        ("backends:\n  catalog: {table_prefix: 'Bad-'}\n", "table_prefix"),
        ("backends:\n  catalog: {db_schema: 'a b'}\n", "db_schema"),
    ],
)
def test_invalid_configs_raise_config_error(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=match):
        load_config([path])


def test_catalog_scope_patterns_match_the_catalog_package() -> None:
    """Config repeats the catalog's identifier patterns (it must not import SQLAlchemy)."""
    from envloom.catalog import tables
    from envloom.config.models import CatalogBackendConfig

    fields = CatalogBackendConfig.model_fields
    patterns = {
        name: next(m.pattern for m in fields[name].metadata if hasattr(m, "pattern"))
        for name in ("db_schema", "table_prefix")
    }
    assert patterns == {
        "db_schema": tables.SCHEMA_PATTERN,
        "table_prefix": tables.TABLE_PREFIX_PATTERN,
    }
