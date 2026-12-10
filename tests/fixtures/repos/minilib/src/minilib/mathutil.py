"""Small numeric helpers."""

from collections.abc import Sequence


def clamp(value: float, low: float, high: float) -> float:
    """Limit ``value`` to ``[low, high]``."""
    if low > high:
        raise ValueError("low must not exceed high")
    if value < low:
        return low
    if value > high:
        return high
    return value


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean."""
    if len(values) == 0:
        raise ValueError("mean of empty sequence")
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


def is_prime(n: int) -> bool:
    """Whether ``n`` is prime."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True
