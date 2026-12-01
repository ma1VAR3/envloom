"""Loading and layering YAML configuration.

Precedence (``docs/12``): built-in defaults < workspace file < preset < session/command file
< overrides. Later layers are deep-merged over earlier ones; lists and scalars replace, mappings
merge.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from envloom.config.models import EnvloomConfig
from envloom.errors import ConfigError

__all__ = ["deep_merge", "load_config", "load_yaml_mapping"]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``override`` merged in; nested mappings merge, others replace."""
    out: dict[str, Any] = dict(base)
    for key, value in override.items():
        current = out.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(current, value)
        else:
            out[key] = value
    return out


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping (an empty file is an empty mapping)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a mapping at the top level")
    return data


def load_config(
    layers: Sequence[Path] = (), overrides: Mapping[str, Any] | None = None
) -> EnvloomConfig:
    """Build the effective configuration from YAML layers (lowest precedence first) and overrides.

    Raises:
        ConfigError: If a file cannot be read or the merged result is invalid. The message
            lists every invalid key so users can fix all problems at once.
    """
    merged: dict[str, Any] = {}
    for path in layers:
        merged = deep_merge(merged, load_yaml_mapping(path))
    if overrides:
        merged = deep_merge(merged, overrides)
    try:
        return EnvloomConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration:\n{exc}") from exc
