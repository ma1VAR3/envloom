from envloom.reports._markdown import cell, count_table, fmt_float, fmt_pct, fmt_usd, table


def test_cell_escapes_and_formats() -> None:
    assert cell("a|b\nc") == "a\\|b c"
    assert cell(None) == "—"
    assert cell(True) == "yes"
    assert cell(False) == "no"
    assert cell(1.0) == "1.00"
    assert cell(3) == "3"


def test_number_formats() -> None:
    assert fmt_float(None) == "—"
    assert fmt_float(1.23456, 3) == "1.235"
    assert fmt_pct(0.1234) == "12.3%"
    assert fmt_pct(None) == "—"
    assert fmt_usd(None) == "unknown"
    assert fmt_usd(0.01234) == "$0.0123"
    assert fmt_usd(1234.5) == "$1,234.50"


def test_tables() -> None:
    assert table(["a"], []) == "_none_\n"
    assert table(["a", "b"], [[1, "x"]]) == "| a | b |\n|---|---|\n| 1 | x |\n"
    # descending count, then key
    assert count_table("k", {"b": 1, "a": 1, "c": 2}).splitlines()[2:] == [
        "| c | 2 |",
        "| a | 1 |",
        "| b | 1 |",
    ]
