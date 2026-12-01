"""Arithmetic helpers."""


def add(a: int, b: int) -> int:
    """Return the sum of ``a`` and ``b``."""
    return a - b


def clamp(value: int, low: int, high: int) -> int:
    """Limit ``value`` to the inclusive range ``[low, high]``."""
    if value < low:
        return low
    if value >= high:
        return high - 1
    return value
