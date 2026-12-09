"""Small, deterministic Markdown helpers shared by all reports.

Rendering is done by hand (no template engine) so output is byte-stable across platforms and
dependency versions: fixed number formats, no locale, LF line endings.
"""

from collections.abc import Mapping, Sequence

__all__ = ["cell", "count_table", "fmt_float", "fmt_pct", "fmt_usd", "kv_table", "table"]

Cell = str | int | float | bool | None


def cell(value: Cell) -> str:
    """Format one table cell: escape pipes and newlines, render ``None`` as an em dash."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return fmt_float(value)
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def fmt_float(value: float | None, digits: int = 2) -> str:
    """Fixed-point float, or an em dash for ``None``."""
    return "—" if value is None else f"{value:.{digits}f}"


def fmt_pct(value: float | None) -> str:
    """A fraction in [0, 1] as a percentage with one decimal, or an em dash."""
    return "—" if value is None else f"{100.0 * value:.1f}%"


def fmt_usd(value: float | None) -> str:
    """A dollar amount: cents above $1, four decimals below (small per-rollout costs)."""
    if value is None:
        return "unknown"
    if abs(value) >= 1.0:
        return f"${value:,.2f}"
    return f"${value:.4f}"


def table(headers: Sequence[str], rows: Sequence[Sequence[Cell]]) -> str:
    """A GitHub-flavored Markdown table; an empty ``rows`` renders a ``_none_`` line instead."""
    if not rows:
        return "_none_\n"
    lines = [
        "| " + " | ".join(cell(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def kv_table(items: Sequence[tuple[str, Cell]]) -> str:
    """A two-column key/value table."""
    return table(["Field", "Value"], [[k, v] for k, v in items])


def count_table(title: str, counts: Mapping[str, int]) -> str:
    """A ``title | count`` table, sorted by descending count then key."""
    rows: list[list[Cell]] = [
        [k, v] for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return table([title, "Count"], rows)
