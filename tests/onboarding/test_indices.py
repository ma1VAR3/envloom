"""Tests for the function index, docs index, coverage map and split (docs/03 steps 5-9)."""

import json
from pathlib import Path

from envloom.onboarding.coverage_map import build_coverage_map, line_rate
from envloom.onboarding.docs_index import (
    MAX_PASSAGE_CHARS,
    api_doc_coverage,
    build_docs_index,
    prose_passages,
)
from envloom.onboarding.functions import build_function_index, measure_size
from envloom.onboarding.layout import discover_layout
from envloom.onboarding.split import split_tests
from envloom.schemas import FunctionIndex

FIXTURE_INDEX = Path(__file__).parents[1] / "fixtures" / "indices" / "minilib"


def test_function_index_matches_fixture(minilib_src: Path) -> None:
    layout = discover_layout(minilib_src)
    fi = build_function_index("r-minilib-00000000", minilib_src, layout)
    expected = FunctionIndex.model_validate_json(
        (FIXTURE_INDEX / "function_index.json").read_text()
    )
    got = {f.qualname: f for f in fi.functions}
    for ref in expected.functions:
        f = got[ref.qualname]
        assert (f.file, f.line_start, f.line_end) == (ref.file, ref.line_start, ref.line_end)
        assert (f.statements, f.complexity, f.public) == (
            ref.statements,
            ref.complexity,
            ref.public,
        )
        assert (f.is_method, f.is_dunder, f.has_docstring) == (
            ref.is_method,
            ref.is_dunder,
            ref.has_docstring,
        )
    size = measure_size(minilib_src, layout)
    assert size.modules == 4 and size.files == 4 and 50 < size.loc < 150


def test_function_index_features(tmp_path: Path) -> None:
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "_impl.py").write_text("def hidden():\n    return 1\n")
    (pkg / "m.py").write_text(
        "class A:\n"
        "    @property\n"
        "    def v(self):\n        return helper(1) if self else 0\n"
        "    def _p(self): return 1\n"
        "    class B:\n        def inner(self):\n            pass\n"
        "def helper(x):\n"
        "    def nested():\n        return x\n"
        "    try:\n        return [i for i in x if i and x]\n"
        "    except ValueError:\n        return None\n"
        "    match x:\n        case 1:\n            return 1\n"
    )
    (pkg / "bad.py").write_text("print 'x'\n")
    fi = build_function_index("r-x-00000000", tmp_path, discover_layout(tmp_path))
    by = {f.qualname: f for f in fi.functions}
    assert set(by) == {"hidden", "A.v", "A._p", "A.B.inner", "helper"}
    assert not by["hidden"].public and not by["A._p"].public
    assert by["A.v"].is_property and by["A.v"].internal_apis == 1
    assert by["helper"].call_sites == 1 and by["helper"].complexity == 5
    assert by["A._p"].statements == 1


def test_docs_index(minilib_src: Path) -> None:
    layout = discover_layout(minilib_src)
    passages = build_docs_index(minilib_src, layout)
    sources = {p.source for p in passages}
    assert sources == {"markdown", "readme", "docstrings"}
    for p in passages:
        if p.source != "docstrings":
            text = (minilib_src / p.path).read_text()
            assert text[p.start : p.end] == p.text
            assert len(p.text) <= MAX_PASSAGE_CHARS
    api = [p for p in passages if p.path == "docs/api.md"]
    assert api[0].text.startswith("# API\n\n## textutil")  # headings stay with their content
    doc = next(p for p in passages if p.symbol == "BoundedStack.push")
    assert doc.text == "Add ``item`` on top." and doc.line_start == 14
    assert len({p.passage_id for p in passages}) == len(passages)
    fi = build_function_index("r", minilib_src, layout)
    assert api_doc_coverage(fi.functions, passages) == 1.0
    assert api_doc_coverage([], passages) == 0.0


def test_prose_splitting_and_rst() -> None:
    para = ("word " * 100).strip()
    text = "Title\n=====\n\n" + "\n\n".join([para] * 8) + "\n\nSub\n---\n\nend\n"
    ps = prose_passages(text, "docs/x.rst", "rst", "sphinx")
    assert len(ps) >= 3 and all(len(p.text) <= MAX_PASSAGE_CHARS for p in ps)
    assert ps[0].heading == "Title" and ps[-1].heading == "Sub"
    long_block = "\n".join(["x" * 90] * 40)
    ps = prose_passages(long_block, "a.md", "md", "markdown", grounding=False)
    assert len(ps) == 3 and not ps[0].grounding
    assert all(long_block[p.start : p.end] == p.text for p in ps)


def test_sphinx_and_changelog_detection(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "conf.py").write_text("")
    (tmp_path / "docs" / "index.rst").write_text("Intro\n=====\n\nUse ``frob``.\n")
    (tmp_path / "docs" / "changelog.rst").write_text("1.0\n---\n\nfrob fixed\n")
    (tmp_path / "CHANGES.md").write_text("# 1.0\n")
    (tmp_path / "README").write_text("hello")
    passages = build_docs_index(tmp_path, discover_layout(tmp_path))
    by_path = {p.path: p for p in passages}
    assert by_path["docs/index.rst"].source == "sphinx"
    assert not by_path["docs/changelog.rst"].grounding and not by_path["CHANGES.md"].grounding
    assert by_path["README"].source == "readme"


def test_coverage_map_keeps_only_usable_tests() -> None:
    cov = {
        "files": {
            "src/p/a.py": {"contexts": {"3": ["t::a", "t::flaky", ""], "4": ["t::flaky"]}},
            "src/p/b.py": {"contexts": {"1": [""]}},
        },
        "totals": {"num_statements": 10, "covered_lines": 7},
    }
    cmap = build_coverage_map("r-x", cov, {"t::a", "t::b"})
    assert cmap.tests == ["t::a"] and cmap.files == {"src/p/a.py": {"3": [0]}}
    assert line_rate(cov) == 0.7 and line_rate({}) == 0.0


def test_split_is_seeded_stratified_and_stable() -> None:
    tests = [f"tests/test_{m}.py::t{i}" for m in "abcd" for i in range(10)] + ["tests/one.py::x"]
    vis, hid = split_tests(tests, seed=1, repo_id="r-x", ratio=0.5)
    assert sorted(vis + hid) == sorted(tests) and not set(vis) & set(hid)
    for m in "abcd":
        assert sum(t.startswith(f"tests/test_{m}") for t in vis) == 5
    assert split_tests(list(reversed(tests)), seed=1, repo_id="r-x", ratio=0.5) == (vis, hid)
    assert split_tests(tests, seed=2, repo_id="r-x", ratio=0.5) != (vis, hid)
    v2, _ = split_tests(tests, seed=1, repo_id="r-x", ratio=0.5, stratify_by="none")
    assert 15 <= len(v2) <= 25
    assert json.dumps(vis) == json.dumps(sorted(vis))
