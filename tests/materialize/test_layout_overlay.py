"""Tests for layout helpers, overlays, task files and batched test runs."""

import base64
import json
import shutil
from pathlib import Path

import pytest

from envloom.materialize.layout import (
    LayoutError,
    find_package_dir,
    nodeid_key,
    pythonpath_for,
    ship_visible_tests,
)
from envloom.materialize.overlay import (
    OverlayManifest,
    agent_tree,
    emulate_base_tree,
    write_overlay,
)
from envloom.materialize.taskfiles import toml_value
from envloom.materialize.testrun import TestRun, run_test_batch
from envloom.sandbox.base import ExecRequest, ExecResult, ImageRef
from envloom.sandbox.local import UnsafeLocalSandbox
from tests.fakes import MINILIB_REPO_ID, minilib_context

MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"


def test_package_dir_and_pythonpath(tmp_path: Path) -> None:
    files = ["src/minilib/mathutil.py"]
    assert find_package_dir(MINILIB, "minilib", files) == "src/minilib"
    assert find_package_dir(MINILIB, "renamed", files) == "src/minilib"
    assert pythonpath_for("src/minilib") == [".", "src"]
    assert pythonpath_for("pkg") == ["."]
    with pytest.raises(LayoutError):
        find_package_dir(tmp_path, "x", ["a/b.py"])


def test_nodeid_key() -> None:
    assert nodeid_key("t/test_a.py::TestC::test_x[1]") == ("TestC", "test_x")
    assert nodeid_key("t/test_a.py") == ()


def test_ship_visible_tests_removes_hidden(tmp_path: Path) -> None:
    root = tmp_path / "r"
    (root / "t").mkdir(parents=True)
    (root / "t/test_mixed.py").write_text(
        "import pytest\n\n\ndef test_keep():\n    pass\n\n\ndef test_hide():\n    pass\n\n\n"
        "@pytest.mark.parametrize('n', [1, 2])\ndef test_param(n):\n    pass\n\n\n"
        "class TestC:\n    def test_m(self):\n        pass\n\n    def test_v(self):\n        pass\n"
    )
    (root / "t/test_hidden.py").write_text("def test_h():\n    pass\n")
    (root / "t/test_bad.py").write_text("def (:\n")
    all_tests = [
        "t/test_mixed.py::test_keep",
        "t/test_mixed.py::test_hide",
        "t/test_mixed.py::test_param[1]",
        "t/test_mixed.py::test_param[2]",
        "t/test_mixed.py::TestC::test_m",
        "t/test_mixed.py::TestC::test_v",
        "t/test_hidden.py::test_h",
        "t/test_bad.py::test_a",
        "t/test_bad.py::test_b",
    ]
    hidden = [
        "t/test_mixed.py::test_hide",
        "t/test_mixed.py::test_param[2]",
        "t/test_mixed.py::TestC::test_m",
        "t/test_hidden.py::test_h",
        "t/test_bad.py::test_b",
    ]
    shipped = ship_visible_tests(root, all_tests, hidden)
    assert shipped == {"t/test_mixed.py::test_keep", "t/test_mixed.py::TestC::test_v"}
    text = (root / "t/test_mixed.py").read_text()
    assert "test_hide" not in text and "test_param" not in text and "def test_m" not in text
    assert "def test_v" in text
    assert not (root / "t/test_hidden.py").exists()
    assert not (root / "t/test_bad.py").exists()


def test_write_overlay_and_manifest_validation(tmp_path: Path) -> None:
    m = write_overlay(
        tmp_path / "env",
        {"b.py": b"b", "a/x.py": b"x"},
        base_image="img@sha256:1",
        repo_asset_version="ra-000000000000",
        delete=["old.py"],
        extra_dockerfile_lines=["RUN true"],
    )
    assert [f.path for f in m.files] == ["a/x.py", "b.py"]
    assert OverlayManifest.model_validate_json((tmp_path / "env/overlay.json").read_text()) == m
    docker = (tmp_path / "env/Dockerfile").read_text()
    assert docker == "FROM img@sha256:1\nRUN true\nCOPY overlay/ /app/\nRUN rm -rf /app/old.py\n"
    with pytest.raises(ValueError):
        write_overlay(tmp_path / "e2", {}, base_image="i", repo_asset_version="ra-0")
    with pytest.raises(ValueError, match="normalized"):
        OverlayManifest(base_image="i", repo_asset_version="r", delete=["../x"])
    with pytest.raises(ValueError, match="both"):
        OverlayManifest.model_validate(
            {
                "base_image": "i",
                "repo_asset_version": "r",
                "files": [{"path": "a", "sha256": "0" * 64}],
                "delete": ["a"],
            }
        )
    with pytest.raises(ValueError, match="sorted"):
        OverlayManifest(base_image="i", repo_asset_version="r", delete=["b", "a"])


def test_agent_tree_emulates_base_plus_overlay(tmp_path: Path) -> None:
    ctx = minilib_context(tmp_path / "ctx")
    task = tmp_path / "task"
    write_overlay(
        task / "environment",
        {"src/minilib/extra.py": b"Y = 2\n"},
        base_image="i",
        repo_asset_version="ra-000000000000",
        delete=["README.md"],
    )
    (task / "task.toml").write_text(f'[metadata]\nrepo_id = "{MINILIB_REPO_ID}"\n')
    app = agent_tree(task, ctx, MINILIB_REPO_ID, tmp_path / "app")
    assert (app / "src/minilib/extra.py").read_text() == "Y = 2\n"
    assert not (app / "README.md").exists()
    assert not (app / "tests/test_stack.py").exists()  # hidden-only test file removed
    assert "test_mean_empty" not in (app / "tests/test_mathutil.py").read_text()


def test_emulated_base_tree_adds_install_generated_files(tmp_path: Path) -> None:
    # The image build can write files (an install-time _version.py) that the stored fork lacks.
    ctx = minilib_context(tmp_path / "ctx")
    app = emulate_base_tree(ctx, MINILIB_REPO_ID, tmp_path / "plain")
    assert not (app / "src/minilib/_version.py").exists()  # no base_generated: nothing added
    generated = {"src/minilib/_version.py": base64.b64encode(b"version = '0.0.0'\n").decode()}
    ctx.storage.write_bytes(
        f"repos/{MINILIB_REPO_ID}/base/generated.json", json.dumps(generated).encode()
    )
    app = emulate_base_tree(ctx, MINILIB_REPO_ID, tmp_path / "app")
    assert (app / "src/minilib/_version.py").read_bytes() == b"version = '0.0.0'\n"


def test_toml_value() -> None:
    assert toml_value(True) == "true"
    assert toml_value(3) == "3" and toml_value(1.5) == "1.5"
    assert toml_value('a"b') == '"a\\"b"'
    assert toml_value({"b": 1, "a": [1, "x"]}) == '{ "a" = [1, "x"], "b" = 1 }'
    assert toml_value({}) == "{}"
    with pytest.raises(TypeError):
        toml_value(object())


class _BrokenSandbox(UnsafeLocalSandbox):
    def exec(self, request: ExecRequest) -> ExecResult:
        return ExecResult(exit_code=None, stdout="", stderr="gone", duration_s=0.0, timed_out=True)


def test_run_test_batch(tmp_path: Path) -> None:
    repo = shutil.copytree(MINILIB, tmp_path / "repo")
    image = ImageRef(tag="x")
    runs = [
        TestRun("ok", ["tests/test_stack.py::test_len"]),
        TestRun("bad", ["tests/test_stack.py::test_len"], {"src/minilib/stack.py": "x = (\n"}),
    ]
    out = run_test_batch(
        UnsafeLocalSandbox(), image, repo, runs, pythonpath=["src"], scratch=tmp_path
    )
    assert out["ok"].failing() == [] and not out["ok"].import_failure
    assert out["bad"].import_failure and out["bad"].failing() == ["tests/test_stack.py::test_len"]
    assert (
        run_test_batch(UnsafeLocalSandbox(), image, repo, [], pythonpath=[], scratch=tmp_path) == {}
    )
    broken = run_test_batch(
        _BrokenSandbox(), image, repo, runs, pythonpath=["src"], scratch=tmp_path
    )
    assert {o.status for o in broken.values()} == {"infra"}
    with pytest.raises(ValueError, match="unique"):
        run_test_batch(
            UnsafeLocalSandbox(), image, repo, [runs[0], runs[0]], pythonpath=[], scratch=tmp_path
        )
    assert json.loads(json.dumps(out["ok"].model_dump()))["status"] == "ok"
