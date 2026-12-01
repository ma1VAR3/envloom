"""Derived seeds and random generators.

Implements ``docs/09-reproducibility-and-caching.md`` §2: every random decision uses a generator
seeded from ``(global_seed, scope...)``, so adding a repo or a unit never changes randomness
elsewhere (D-10). Never use the global ``random`` module or numpy's global state in envloom code.
"""

import hashlib

import numpy as np

__all__ = ["derive_seed", "make_rng", "scope_path"]


def scope_path(*scope: str) -> str:
    """Join scope components into the stable string recorded in provenance (``seed_path``)."""
    for part in scope:
        if "/" in part:
            raise ValueError(f"scope components must not contain '/': {part!r}")
    return "/".join(scope)


def derive_seed(global_seed: int, *scope: str) -> int:
    """Derive a 64-bit seed from a global seed and a scope.

    ``seed = int(SHA256(str(global_seed) + "/" + "/".join(scope))[:8 bytes], big-endian)``

    Args:
        global_seed: The workspace or session seed.
        *scope: Stable scope components, e.g. ``("materialize", variant_id)``.

    Returns:
        A non-negative integer below 2**64.
    """
    if global_seed < 0:
        raise ValueError("global_seed must be non-negative")
    material = f"{global_seed}/{scope_path(*scope)}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def make_rng(global_seed: int, *scope: str) -> np.random.Generator:
    """Return a PCG64 generator seeded with :func:`derive_seed` for this scope."""
    return np.random.Generator(np.random.PCG64(derive_seed(global_seed, *scope)))
