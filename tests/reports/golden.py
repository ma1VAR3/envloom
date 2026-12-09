"""Golden-file assertions for rendered Markdown. Regenerate with ``ENVLOOM_UPDATE_GOLDEN=1``."""

import os
from pathlib import Path

GOLDEN_DIR = Path(__file__).parent / "golden"


def assert_golden(name: str, text: str) -> None:
    """Compare ``text`` with ``golden/<name>``; rewrite the file when updating goldens."""
    path = GOLDEN_DIR / name
    if os.environ.get("ENVLOOM_UPDATE_GOLDEN") == "1":
        path.write_text(text, encoding="utf-8", newline="\n")
    assert path.exists(), f"missing golden {path}; run with ENVLOOM_UPDATE_GOLDEN=1"
    assert text == path.read_text(encoding="utf-8"), f"{name} differs from its golden file"
