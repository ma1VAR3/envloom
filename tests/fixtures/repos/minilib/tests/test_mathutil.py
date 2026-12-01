import pytest

from minilib.mathutil import clamp, is_prime, mean


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5


def test_clamp_low():
    assert clamp(-1, 0, 10) == 0


def test_clamp_high():
    assert clamp(11, 0, 10) == 10


def test_clamp_bounds_inclusive():
    assert clamp(10, 0, 10) == 10
    assert clamp(0, 0, 10) == 0


def test_clamp_invalid_range():
    with pytest.raises(ValueError):
        clamp(1, 5, 0)


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_single():
    assert mean([7]) == 7


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


@pytest.mark.parametrize("n", [2, 3, 5, 7, 11, 13, 97])
def test_is_prime_true(n):
    assert is_prime(n)


@pytest.mark.parametrize("n", [-3, 0, 1, 4, 9, 15, 25, 100])
def test_is_prime_false(n):
    assert not is_prime(n)
