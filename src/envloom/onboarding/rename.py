# ruff: noqa: N802  # libcst visitor method names are fixed by the library
"""Step 8 of onboarding: rename the repository to a fork namespace (D-24, ``docs/03`` §2).

The library's import packages are renamed (``pyparsing`` → ``acme_parsing``) and every reference
is rewritten so the fork behaves exactly like the original:

* Python files are transformed with libcst: import statements, names bound by ``import <pkg>``,
  dotted/path-like string literals (``"pkg.mod:func"``, ``"src/pkg/data"``), strings containing an
  import statement for the package (generated code), docstrings (doctests),
  comments, and the first argument of module/distribution lookups (``import_module("pkg")``,
  ``version("dist-name")``).
* Text files (docs, configs, ``MANIFEST.in``) get a whole-word replacement.
* The distribution name in packaging metadata becomes the namespace.
* Upstream provenance files that do not affect licensing (CI configs, funding, code of conduct)
  are removed. License notices are kept. The fork has no VCS history.

Bare string literals equal to the package name are left alone on purpose: they are often not
module references (``getattr(obj, "attr")``). The post-rename test run catches the rest.
"""

import logging
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst

from envloom.onboarding.layout import ProjectLayout

__all__ = [
    "RenameResult",
    "fork_namespace",
    "plan_rename",
    "rename_text",
    "rename_tree",
    "resolve_symlinks",
]

logger = logging.getLogger(__name__)

_TEXT_SUFFIXES = frozenset(
    {".md", ".markdown", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".in"}
)
_PROVENANCE = (
    ".github",
    ".gitlab-ci.yml",
    ".travis.yml",
    ".readthedocs.yml",
    ".readthedocs.yaml",
    ".pre-commit-config.yaml",
    ".git-blame-ignore-revs",
    ".mailmap",
    "codecov.yml",
    ".codecov.yml",
    "CODE_OF_CONDUCT.md",
    "CODE_OF_CONDUCT.rst",
    "SECURITY.md",
    "FUNDING.yml",
    ".gitmodules",
)
_LOOKUP_CALLS = frozenset(
    {
        "import_module",
        "__import__",
        "importorskip",
        "find_spec",
        "getLogger",
        "version",
        "metadata",
        "distribution",
        "files",
        "requires",
        "get_distribution",
        "require",
    }
)
_PATHLIKE = re.compile(r"^[\w.:/*-]+$")


def fork_namespace(name: str, prefix: str) -> str:
    """Neutral fork name for an import name: ``prefix`` + name without a ``py`` prefix/suffix."""
    base = name.lower()
    if base.startswith(prefix):
        return base
    for affix in ("py", "python"):
        if base.startswith(affix) and len(base) - len(affix) >= 3:
            base = base[len(affix) :].lstrip("_")
    if base.endswith("py") and len(base) >= 5:
        base = base[:-2].rstrip("_")
    return f"{prefix}{base}"


def plan_rename(layout: ProjectLayout, prefix: str) -> dict[str, str]:
    """Map every top-level import name of the library to its fork name (collision-free)."""
    out: dict[str, str] = {}
    for name in layout.import_names:
        new = fork_namespace(name, prefix)
        while new in out.values() or new in layout.import_names:
            new += "_"
        out[name] = new
    return out


def _word_re(names: Mapping[str, str]) -> re.Pattern[str]:
    alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_])({alts})(?![A-Za-z0-9_])")


def rename_text(text: str, names: Mapping[str, str]) -> str:
    """Whole-word replacement of every key of ``names``."""
    if not names:
        return text
    pattern = _word_re(names)
    return pattern.sub(lambda m: names[m.group(1)], text)


def _dotted(expr: cst.BaseExpression) -> str | None:
    if isinstance(expr, cst.Name):
        return expr.value
    if isinstance(expr, cst.Attribute):
        head = _dotted(expr.value)
        return f"{head}.{expr.attr.value}" if head else None
    return None


def _rename_dotted(expr: cst.BaseExpression, names: Mapping[str, str]) -> cst.BaseExpression:
    if isinstance(expr, cst.Name):
        return expr.with_changes(value=names.get(expr.value, expr.value))
    if isinstance(expr, cst.Attribute):
        return expr.with_changes(value=_rename_dotted(expr.value, names))
    return expr


class _BindingFinder(cst.CSTVisitor):
    """Old names bound in a module by ``import pkg`` / ``import pkg.sub`` (no alias)."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = names
        self.bound: set[str] = set()
        self.docstrings: set[int] = set()

    def visit_Import(self, node: cst.Import) -> None:
        for alias in node.names:
            dotted = _dotted(alias.name) or ""
            head = dotted.split(".")[0]
            if head in self.names and alias.asname is None:
                self.bound.add(head)

    def _doc(self, body: object) -> None:
        if not isinstance(body, list | tuple) or not body:
            return
        first = body[0]
        if (
            isinstance(first, cst.SimpleStatementLine)
            and first.body
            and isinstance(first.body[0], cst.Expr)
        ):
            value = first.body[0].value
            if isinstance(value, cst.SimpleString):
                self.docstrings.add(id(value))
            elif isinstance(value, cst.ConcatenatedString):
                for part in (value.left, value.right):
                    if isinstance(part, cst.SimpleString):
                        self.docstrings.add(id(part))

    def visit_Module(self, node: cst.Module) -> None:
        self._doc(node.body)

    def visit_ClassDef(self, node: cst.ClassDef) -> None:
        self._doc(node.body.body)

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        self._doc(node.body.body)


class _Renamer(cst.CSTTransformer):
    def __init__(
        self,
        names: Mapping[str, str],
        dist_names: Mapping[str, str],
        bound: set[str],
        docstrings: set[int],
    ) -> None:
        self.names = names
        self.dist_names = dist_names
        self.bound = bound
        self.docstrings = docstrings
        self.word = _word_re(names)
        alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        # Generated code such as ``"from jinja2.runtime import "`` (template compilers).
        # Also ``"__import__('attr._make')"`` (attrs' generated methods).
        self.import_stmt = re.compile(
            rf"(?:\b(?:from|import)\s+|(?:__import__|import_module)\(\s*[\"'])(?:{alts})"
            r"(?![A-Za-z0-9_])"
        )
        self._skip: set[int] = set()

    # --- imports
    def leave_Import(self, original_node: cst.Import, updated_node: cst.Import) -> cst.Import:
        aliases = [
            a.with_changes(name=_rename_dotted(a.name, self.names)) for a in updated_node.names
        ]
        return updated_node.with_changes(names=aliases)

    def leave_ImportFrom(
        self, original_node: cst.ImportFrom, updated_node: cst.ImportFrom
    ) -> cst.ImportFrom:
        if updated_node.relative or updated_node.module is None:
            return updated_node
        module = _rename_dotted(updated_node.module, self.names)
        assert isinstance(module, cst.Name | cst.Attribute)
        return updated_node.with_changes(module=module)

    # --- names bound by ``import pkg``; never attribute names, keywords or parameters
    def visit_Attribute(self, node: cst.Attribute) -> None:
        self._skip.add(id(node.attr))

    def visit_Arg(self, node: cst.Arg) -> None:
        if node.keyword is not None:
            self._skip.add(id(node.keyword))

    def visit_Param(self, node: cst.Param) -> None:
        self._skip.add(id(node.name))

    def visit_ImportAlias(self, node: cst.ImportAlias) -> None:
        if node.asname is not None and isinstance(node.asname.name, cst.Name):
            self._skip.add(id(node.asname.name))

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:
        if id(original_node) in self._skip or original_node.value not in self.bound:
            return updated_node
        return updated_node.with_changes(value=self.names[original_node.value])

    # --- strings and comments
    def leave_SimpleString(
        self, original_node: cst.SimpleString, updated_node: cst.SimpleString
    ) -> cst.SimpleString:
        raw = updated_node.value
        quote_len = len(updated_node.quote)
        prefix_len = len(updated_node.prefix)
        content = raw[prefix_len + quote_len : len(raw) - quote_len]
        rewrite = (
            id(original_node) in self.docstrings
            or ">>>" in content
            or self.import_stmt.search(content) is not None
            or (
                _PATHLIKE.match(content) is not None
                and content not in self.names
                and self.word.search(content) is not None
            )
        )
        if not rewrite:
            return updated_node
        new = self.word.sub(lambda m: self.names[m.group(1)], content)
        return updated_node.with_changes(
            value=raw[: prefix_len + quote_len] + new + raw[len(raw) - quote_len :]
        )

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
        func = updated_node.func
        name = (
            func.value
            if isinstance(func, cst.Name)
            else func.attr.value
            if isinstance(func, cst.Attribute)
            else None
        )
        if name not in _LOOKUP_CALLS or not updated_node.args:
            return updated_node
        first = updated_node.args[0]
        if not isinstance(first.value, cst.SimpleString):
            return updated_node
        literal = first.value
        value = literal.evaluated_value
        if not isinstance(value, str):
            return updated_node
        target = self.names.get(value) or self.dist_names.get(value)
        if target is None:
            return updated_node
        quote = literal.quote
        new_arg = first.with_changes(value=literal.with_changes(value=f"{quote}{target}{quote}"))
        return updated_node.with_changes(args=[new_arg, *updated_node.args[1:]])

    def leave_Comment(self, original_node: cst.Comment, updated_node: cst.Comment) -> cst.Comment:
        return updated_node.with_changes(value=rename_text(updated_node.value, self.names))


def rename_python(source: str, names: Mapping[str, str], dist_names: Mapping[str, str]) -> str:
    """Rename one Python module's source.

    Raises:
        libcst.ParserSyntaxError: If the source cannot be parsed.
    """
    module = cst.parse_module(source)
    finder = _BindingFinder(names)
    module.visit(finder)
    renamer = _Renamer(names, dist_names, finder.bound, finder.docstrings)
    return module.visit(renamer).code


_DIST_FIELD = re.compile(r"(?m)^(\s*name\s*=\s*)([\"']?)([^\"'\n]+)\2\s*$")


def _rename_dist(text: str, old: str, new: str) -> str:
    def sub(match: re.Match[str]) -> str:
        if match.group(3).strip() != old:
            return match.group(0)
        quote = match.group(2)
        return f"{match.group(1)}{quote}{new}{quote}"

    return _DIST_FIELD.sub(sub, text)


@dataclass(slots=True)
class RenameResult:
    """Outcome of renaming a tree."""

    namespace: str
    rename_map: dict[str, str]
    changed_files: int = 0
    unparsable: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def resolve_symlinks(root: Path) -> list[str]:
    """Replace every symlink under ``root`` by a copy of its target, or drop it.

    Storage keeps regular files only, so a tree with symlinks would hash (and build) differently
    from its stored copy. A link to a regular file inside ``root`` becomes a copy of that file;
    links to directories, to anything outside ``root`` and dangling links are removed.

    Returns:
        The removed links (relative POSIX paths), sorted.
    """
    base = root.resolve()
    links: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):  # does not follow directory links
        here = Path(dirpath)
        links += [here / n for n in dirnames + filenames if (here / n).is_symlink()]
    targets: dict[Path, Path | None] = {}
    for link in links:
        target = link.resolve()
        inside = target == base or base in target.parents
        targets[link] = target if inside and target.is_file() else None
    dropped: list[str] = []
    for link, source in sorted(targets.items(), key=lambda kv: kv[0]):
        data = source.read_bytes() if source is not None else None
        link.unlink()
        if data is None:
            dropped.append(link.relative_to(base).as_posix())
        else:
            link.write_bytes(data)
    return sorted(dropped)


def rename_tree(
    src: Path,
    dest: Path,
    layout: ProjectLayout,
    rename_map: Mapping[str, str],
) -> RenameResult:
    """Copy ``src`` to ``dest`` (must not exist) as the renamed fork.

    Args:
        src: Pristine source tree.
        dest: Output directory.
        layout: Layout of ``src``.
        rename_map: Old → new top-level import names (from :func:`plan_rename`).
    """
    shutil.copytree(src, dest, symlinks=True)
    dropped_links = resolve_symlinks(dest)
    names = dict(rename_map)
    primary_new = names.get(layout.primary, layout.primary)
    dist_names = {layout.dist_name: primary_new} if names and layout.dist_name not in names else {}
    result = RenameResult(namespace=primary_new, rename_map={**names, **dist_names})
    result.removed.extend(dropped_links)
    for rel in _PROVENANCE:
        target = dest / rel
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
            result.removed.append(rel)
        elif target.exists() or target.is_symlink():
            target.unlink()
            result.removed.append(rel)
    if not names:
        return result
    base = dest / layout.import_root
    for old, new in sorted(names.items()):
        for suffix in ("", ".py", ".pyi"):
            path = base / f"{old}{suffix}"
            if path.exists():
                path.rename(base / f"{new}{suffix}")
    for path in sorted(p for p in dest.rglob("*") if p.is_file() and not p.is_symlink()):
        rel = path.relative_to(dest).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if path.suffix in {".py", ".pyi"}:
            try:
                new_text = rename_python(text, names, dist_names)
            except cst.ParserSyntaxError:
                result.unparsable.append(rel)
                new_text = rename_text(text, names)
            if path.name == "setup.py":
                for old_dist, new_dist in dist_names.items():
                    new_text = re.sub(
                        rf"(\bname\s*=\s*)([\"']){re.escape(old_dist)}\2",
                        rf"\g<1>\g<2>{new_dist}\g<2>",
                        new_text,
                    )
        elif path.suffix in _TEXT_SUFFIXES or path.name in {"MANIFEST.in", "setup.cfg"}:
            new_text = rename_text(text, names)
            if path.name in {"pyproject.toml", "setup.cfg"}:
                for old_dist, new_dist in dist_names.items():
                    new_text = _rename_dist(new_text, old_dist, new_dist)
        else:
            continue
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
            result.changed_files += 1
    if result.unparsable:
        logger.warning("renamed %d unparsable Python files textually", len(result.unparsable))
    return result
