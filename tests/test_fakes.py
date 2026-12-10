"""The shared fakes satisfy the Phase 1 contracts and the fixture indices are schema-valid."""

from pathlib import Path

from envloom.catalog import Catalog
from envloom.families.base import BuildContext, GateContext, MaterializeContext
from envloom.schemas import CoverageMap, DocPassage, FunctionIndex
from envloom.storage import Storage
from tests.fakes import MINILIB_REPO_ID, MemoryCatalog, MemoryStorage, minilib_context


def test_fakes_implement_protocols(tmp_path: Path) -> None:
    assert isinstance(MemoryStorage(), Storage)
    assert isinstance(MemoryCatalog(), Catalog)
    ctx = minilib_context(tmp_path)
    assert isinstance(ctx, BuildContext)
    assert isinstance(ctx, MaterializeContext)
    assert isinstance(ctx, GateContext)


def test_minilib_indices_are_valid(tmp_path: Path) -> None:
    ctx = minilib_context(tmp_path)
    fi = FunctionIndex.model_validate_json(
        ctx.repo_asset(MINILIB_REPO_ID, "function_index").read_text()
    )
    cov = CoverageMap.model_validate_json(
        ctx.repo_asset(MINILIB_REPO_ID, "coverage_map").read_text()
    )
    assert {f.qualname for f in fi.functions} >= {"slugify", "BoundedStack.push"}
    slug = next(f for f in fi.functions if f.qualname == "slugify")
    covering = cov.tests_for_lines(slug.file, range(slug.line_start, slug.line_end + 1))
    assert "tests/test_textutil.py::test_slugify_basic" in covering
    docs = ctx.repo_asset(MINILIB_REPO_ID, "docs_index").read_text().splitlines()
    passages = [DocPassage.model_validate_json(line) for line in docs]
    assert len(passages) == ctx.repo(MINILIB_REPO_ID).docs.passages


def test_memory_storage_roundtrip(tmp_path: Path) -> None:
    st = MemoryStorage()
    digest = st.put_blob(b"x")
    assert st.get_blob(digest) == b"x"
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.txt").write_text("hi")
    assert st.upload_dir(tmp_path / "d", "p") == ["p/f.txt"]
    assert (st.materialize("p") / "f.txt").read_text() == "hi"
