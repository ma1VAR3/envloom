import pytest

from minilib.stack import BoundedStack


def test_push_pop_order():
    s = BoundedStack(3)
    s.push(1)
    s.push(2)
    assert s.pop() == 2
    assert s.pop() == 1


def test_len():
    s = BoundedStack(2)
    s.push("a")
    assert len(s) == 1


def test_overflow():
    s = BoundedStack(1)
    s.push(1)
    with pytest.raises(OverflowError):
        s.push(2)


def test_pop_empty():
    with pytest.raises(IndexError):
        BoundedStack(1).pop()


def test_peek():
    s = BoundedStack(2)
    s.push("x")
    assert s.peek() == "x"
    assert len(s) == 1


def test_peek_empty():
    with pytest.raises(IndexError):
        BoundedStack(1).peek()


def test_invalid_capacity():
    with pytest.raises(ValueError):
        BoundedStack(0)
