"""Tests for derived seeds (docs/09 §2)."""

import pytest

from envloom.seeding import derive_seed, make_rng, scope_path


def test_derive_seed_is_stable_and_scope_sensitive() -> None:
    a = derive_seed(7, "teacher", "s-1", "proposal", "3")
    assert a == derive_seed(7, "teacher", "s-1", "proposal", "3")
    assert a != derive_seed(7, "teacher", "s-1", "proposal", "4")
    assert a != derive_seed(8, "teacher", "s-1", "proposal", "3")
    assert 0 <= a < 2**64


def test_derive_seed_known_value() -> None:
    # Pinned so accidental changes to the derivation (which would break reproducibility) fail CI.
    assert derive_seed(1337, "materialize", "vs-0000000000000000") == 6636477813925706965


def test_rng_streams_are_independent_of_other_scopes() -> None:
    first = make_rng(1, "assets", "r-a").integers(0, 1_000_000, size=5).tolist()
    _ = make_rng(1, "assets", "r-b").integers(0, 1_000_000, size=100)
    again = make_rng(1, "assets", "r-a").integers(0, 1_000_000, size=5).tolist()
    assert first == again


def test_scope_rejects_separator_and_negative_seed() -> None:
    assert scope_path("a", "b") == "a/b"
    with pytest.raises(ValueError):
        scope_path("a/b")
    with pytest.raises(ValueError):
        derive_seed(-1, "x")
