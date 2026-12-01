r"""Deterministic writing of task files (``docs/09`` §3).

Every generated file is written as UTF-8 with ``\\n`` line endings and a fixed mode, never with
timestamps, host paths or user names.
"""

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from envloom.materialize import verifier_kit

__all__ = [
    "KIT_FILENAME",
    "copy_kit",
    "copy_tree",
    "toml_value",
    "write_file",
]

#: File name of the verifier kit inside ``tests/`` and ``solution/``.
KIT_FILENAME = "verifier_kit.py"


def write_file(path: Path, text: str, *, executable: bool = False) -> None:
    """Write ``text`` with normalized newlines and a fixed mode (0755 or 0644)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    path.chmod(0o755 if executable else 0o644)


def copy_tree(src: Path, dst: Path) -> None:
    """Copy a tree byte for byte with fixed file modes (symlinks are skipped)."""
    for path in sorted(src.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        target.chmod(0o644)


def copy_kit(directory: Path) -> Path:
    """Copy the verifier kit into ``directory``."""
    target = directory / KIT_FILENAME
    write_file(target, Path(verifier_kit.__file__).read_text(encoding="utf-8"))
    return target


def toml_value(value: object) -> str:
    """Render a TOML value (strings, numbers, booleans, lists, inline tables)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        items = ", ".join(
            f"{json.dumps(str(k))} = {toml_value(v)}" for k, v in sorted(value.items())
        )
        return "{" + (f" {items} " if items else "") + "}"
    if isinstance(value, Sequence):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot render {type(value).__name__} as TOML")
