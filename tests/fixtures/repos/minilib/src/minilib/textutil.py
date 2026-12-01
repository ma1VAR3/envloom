"""String helpers."""

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    """Lowercase ``text`` and join alphanumeric runs with hyphens."""
    slug = _NON_ALNUM.sub("-", text.lower()).strip("-")
    if not slug:
        raise ValueError("text has no alphanumeric characters")
    return slug


def truncate(text: str, width: int, suffix: str = "...") -> str:
    """Shorten ``text`` to at most ``width`` characters, ending with ``suffix`` if cut."""
    if width < len(suffix):
        raise ValueError("width is smaller than the suffix")
    if len(text) <= width:
        return text
    keep = width - len(suffix)
    return text[:keep] + suffix


def count_words(text: str) -> int:
    """Number of whitespace-separated words."""
    words = text.split()
    total = 0
    for _ in words:
        total += 1
    return total
