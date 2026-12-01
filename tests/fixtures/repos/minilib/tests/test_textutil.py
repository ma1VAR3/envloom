import pytest

from minilib.textutil import count_words, slugify, truncate


def test_slugify_basic():
    assert slugify("Hello World") == "hello-world"


def test_slugify_collapses_runs():
    assert slugify("a  --  b") == "a-b"


def test_slugify_strips_edges():
    assert slugify("  Hi!  ") == "hi"


def test_slugify_empty_raises():
    with pytest.raises(ValueError):
        slugify("!!!")


def test_truncate_fits():
    assert truncate("abc", 5) == "abc"


def test_truncate_exact_width():
    assert truncate("abcde", 5) == "abcde"


def test_truncate_cuts():
    assert truncate("abcdefgh", 6) == "abc..."


def test_truncate_custom_suffix():
    assert truncate("abcdefgh", 4, suffix="~") == "abc~"


def test_truncate_width_too_small():
    with pytest.raises(ValueError):
        truncate("abcdef", 2)


def test_count_words():
    assert count_words("one two  three") == 3


def test_count_words_empty():
    assert count_words("   ") == 0
