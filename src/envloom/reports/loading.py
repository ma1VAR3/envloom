"""Reading report inputs from JSON / JSONL files (used by the CLI until the catalog lands)."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from envloom.errors import ConfigError

__all__ = ["load_records"]

M = TypeVar("M", bound=BaseModel)


def load_records(path: Path, model: type[M]) -> list[M]:
    """Load records of ``model`` from a file.

    ``.jsonl`` files hold one record per non-empty line; other files hold one JSON object or a
    JSON array of objects.

    Raises:
        ConfigError: If the file cannot be read, is not valid JSON, or a record is invalid.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        if path.suffix == ".jsonl":
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            items = data if isinstance(data, list) else [data]
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return [model.model_validate(item) for item in items]
    except ValidationError as exc:
        raise ConfigError(f"invalid {model.__name__} in {path}: {exc}") from exc
