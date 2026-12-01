"""Step 7 of onboarding: the documentation index (``docs/03`` §2).

Passages come from prose documentation (Sphinx, MkDocs, Markdown, reStructuredText, text), the
README, changelogs (indexed but never used for grounding, D-17) and docstrings. Prose is split at
headings and blank lines into passages of at most ~1,500 characters with exact character offsets.
Docstrings are read statically with :mod:`ast` (no repository code is executed).
"""

import ast
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from envloom.ids import canonical_json, sha256_hex
from envloom.onboarding.layout import ProjectLayout
from envloom.schemas.assets import DocPassage, FunctionRecord
from envloom.schemas.repo import DocSource

__all__ = ["MAX_PASSAGE_CHARS", "api_doc_coverage", "build_docs_index"]

#: Target maximum passage length [DEFAULT].
MAX_PASSAGE_CHARS = 1500

_DOC_DIRS = ("docs", "doc", "documentation")
_PROSE_SUFFIXES = {".md": "md", ".markdown": "md", ".rst": "rst", ".txt": "txt"}
_CHANGELOG_RE = re.compile(r"^(change(s|log)|history|news|release[-_]?notes)", re.IGNORECASE)
_SKIP_DIRS = frozenset({"_build", "build", "_static", "_templates", "node_modules", "site"})
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+:._])\1{2,}\s*$")
_BLOCK_SPLIT = re.compile(r"\n[ \t]*\n")


def _passage_id(path: str, start: int, text: str) -> str:
    return "d-" + sha256_hex(canonical_json([path, start, text]))[:12]


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _blocks(text: str) -> Iterator[tuple[int, int]]:
    """Non-blank paragraph spans ``(start, end)`` of ``text``."""
    pos = 0
    for match in _BLOCK_SPLIT.finditer(text):
        if text[pos : match.start()].strip():
            yield _trim(text, pos, match.start())
        pos = match.end()
    if text[pos:].strip():
        yield _trim(text, pos, len(text))


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in " \t\n\r":
        start += 1
    while end > start and text[end - 1] in " \t\n\r":
        end -= 1
    return start, end


def _heading(block: str, kind: str) -> str | None:
    lines = block.splitlines()
    if not lines:
        return None
    if kind == "md":
        match = _MD_HEADING.match(lines[0])
        return match.group(1).strip() if match else None
    if kind == "rst":
        if (
            len(lines) >= 2
            and _RST_UNDERLINE.match(lines[1])
            and lines[0].strip()
            and not _RST_UNDERLINE.match(lines[0])
        ):
            return lines[0].strip()
        if len(lines) >= 3 and _RST_UNDERLINE.match(lines[0]) and _RST_UNDERLINE.match(lines[2]):
            return lines[1].strip()
    return None


def _split_long(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Split an over-long block at line boundaries."""
    chunk_start = start
    pos = start
    while pos < end:
        nl = text.find("\n", pos, end)
        line_end = end if nl == -1 else nl + 1
        if line_end - chunk_start > MAX_PASSAGE_CHARS and pos > chunk_start:
            yield _trim(text, chunk_start, pos)
            chunk_start = pos
        pos = line_end
    if text[chunk_start:end].strip():
        yield _trim(text, chunk_start, end)


def prose_passages(
    text: str, rel: str, kind: str, source: DocSource, *, grounding: bool = True
) -> list[DocPassage]:
    """Split a prose file into passages with exact offsets."""
    passages: list[DocPassage] = []
    heading: str | None = None
    current: list[tuple[int, int]] = []
    current_heading: str | None = None

    def flush() -> None:
        if not current:
            return
        start, end = current[0][0], current[-1][1]
        body = text[start:end]
        passages.append(
            DocPassage(
                passage_id=_passage_id(rel, start, body),
                source=source,
                path=rel,
                start=start,
                end=end,
                line_start=_line_of(text, start),
                line_end=_line_of(text, end),
                heading=current_heading,
                text=body,
                grounding=grounding,
            )
        )
        current.clear()

    only_headings = True
    for start, end in _blocks(text):
        found = _heading(text[start:end], kind)
        if found is not None:
            if not only_headings:  # keep consecutive headings with the content that follows
                flush()
                only_headings = True
            heading = found
        else:
            only_headings = False
        pieces = (
            list(_split_long(text, start, end))
            if end - start > MAX_PASSAGE_CHARS
            else [(start, end)]
        )
        for p_start, p_end in pieces:
            if current and p_end - current[0][0] > MAX_PASSAGE_CHARS:
                flush()
                only_headings = found is not None
            if not current or found is not None:
                current_heading = heading
            current.append((p_start, p_end))
    flush()
    return passages


def _prose_files(root: Path) -> Iterator[tuple[Path, DocSource, bool]]:
    is_mkdocs = (root / "mkdocs.yml").is_file() or (root / "mkdocs.yaml").is_file()
    seen: set[Path] = set()
    for name in _DOC_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        is_sphinx = any(base.rglob("conf.py"))
        for path in sorted(base.rglob("*")):
            rel_parts = path.relative_to(root).parts
            if not path.is_file() or any(p in _SKIP_DIRS or p.startswith(".") for p in rel_parts):
                continue
            kind = _PROSE_SUFFIXES.get(path.suffix.lower())
            if kind is None:
                continue
            seen.add(path)
            changelog = bool(_CHANGELOG_RE.match(path.name))
            source: DocSource
            if is_sphinx and kind in {"rst", "md"}:
                source = "sphinx"
            elif is_mkdocs and kind == "md":
                source = "mkdocs"
            elif kind == "md":
                source = "markdown"
            else:
                source = "other"
            yield path, source, not changelog
    for path in sorted(root.iterdir()):
        if not path.is_file() or path in seen:
            continue
        if path.suffix.lower() not in {*_PROSE_SUFFIXES, ""}:
            continue
        if path.name.upper().startswith("README"):
            yield path, "readme", True
        elif _CHANGELOG_RE.match(path.name):
            yield path, "other", False


def _kind(path: Path) -> str:
    return _PROSE_SUFFIXES.get(path.suffix.lower(), "txt")


def _offset(lines: Sequence[str], starts: Sequence[int], lineno: int, col_bytes: int) -> int:
    line = lines[lineno - 1]
    return starts[lineno - 1] + len(line.encode("utf-8")[:col_bytes].decode("utf-8", "replace"))


def docstring_passages(path: Path, rel: str, module_name: str) -> list[DocPassage]:
    """Passages for the module, class and function docstrings of one file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    lines = text.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    out: list[DocPassage] = []

    def visit(node: ast.AST, qual: list[str]) -> None:
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node, clean=True)
            body = node.body
            if doc and body and isinstance(body[0], ast.Expr):
                lit = body[0]
                assert lit.end_lineno is not None and lit.end_col_offset is not None
                start = _offset(lines, starts, lit.lineno, lit.col_offset)
                end = _offset(lines, starts, lit.end_lineno, lit.end_col_offset)
                symbol = ".".join(qual) if qual else module_name
                for chunk in _chunk_text(doc):
                    out.append(
                        DocPassage(
                            passage_id=_passage_id(rel, start, chunk),
                            source="docstrings",
                            path=rel,
                            start=start,
                            end=end,
                            line_start=lit.lineno,
                            line_end=lit.end_lineno,
                            symbol=symbol,
                            text=chunk,
                        )
                    )
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, [*qual, child.name])

    visit(tree, [])
    return out


def _chunk_text(doc: str) -> list[str]:
    if len(doc) <= MAX_PASSAGE_CHARS:
        return [doc]
    chunks: list[str] = []
    current = ""
    for para in doc.split("\n\n"):
        if current and len(current) + 2 + len(para) > MAX_PASSAGE_CHARS:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def _module_name(rel: str, import_root: str) -> str:
    parts = rel.removesuffix(".py").split("/")
    if import_root != "." and parts[0] == import_root:
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def build_docs_index(root: Path, layout: ProjectLayout) -> list[DocPassage]:
    """All passages of the repository at ``root``, sorted by ``(path, start, passage_id)``."""
    passages: list[DocPassage] = []
    for path, source, grounding in _prose_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        passages.extend(prose_passages(text, rel, _kind(path), source, grounding=grounding))
    for path in layout.library_files(root):
        rel = path.relative_to(root).as_posix()
        passages.extend(docstring_passages(path, rel, _module_name(rel, layout.import_root)))
    passages.sort(key=lambda p: (p.path, p.start, p.passage_id))
    return passages


def api_doc_coverage(functions: Iterable[FunctionRecord], passages: Sequence[DocPassage]) -> float:
    """Fraction of public, non-dunder functions named in at least one non-docstring passage.

    Only grounding passages count (changelogs describe history, not the specification).
    """
    names = sorted({f.qualname.split(".")[-1] for f in functions if f.public and not f.is_dunder})
    if not names:
        return 0.0
    prose = "\n".join(p.text for p in passages if p.source != "docstrings" and p.grounding)
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", prose))
    return sum(1 for n in names if n in words) / len(names)
