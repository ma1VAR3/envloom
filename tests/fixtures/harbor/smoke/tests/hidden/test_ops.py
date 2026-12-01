from calc import add, clamp


def test_add_positive():
    assert add(2, 3) == 5


def test_add_negative():
    assert add(-2, -3) == -5


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5


def test_clamp_high_inclusive():
    assert clamp(10, 0, 10) == 10


def test_clamp_low():
    assert clamp(-1, 0, 10) == 0
