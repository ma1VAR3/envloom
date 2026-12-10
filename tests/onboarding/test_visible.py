"""Tests for test groups, the visible tree and the repo asset version."""

from pathlib import Path

from envloom.onboarding import asset_version_body, repo_asset_version, strip_hidden_tests
from envloom.onboarding.split import split_tests
from envloom.onboarding.visible import build_visible_tree, group_tests
from tests.fakes import minilib_profile

SRC = """import pytest


@pytest.mark.parametrize("x", [1, 2])
def test_param(x):
    assert x


def test_plain():
    pass


class TestBase:
    def test_inherited(self):
        pass

    def test_own(self):
        pass


class TestChild(TestBase):
    def test_child_only(self):
        pass


class TestOnlyHidden:
    def test_a(self):
        pass
"""


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_m.py").write_text(SRC)
    (root / "tests" / "test_all_hidden.py").write_text("def test_x():\n    pass\n")
    (root / "tests" / "helpers.py").write_text("X = 1\n")
    return root


NODES = [
    "tests/test_m.py::test_param[1]",
    "tests/test_m.py::test_param[2]",
    "tests/test_m.py::test_plain",
    "tests/test_m.py::TestBase::test_inherited",
    "tests/test_m.py::TestBase::test_own",
    "tests/test_m.py::TestChild::test_inherited",
    "tests/test_m.py::TestChild::test_own",
    "tests/test_m.py::TestChild::test_child_only",
    "tests/test_m.py::TestOnlyHidden::test_a",
    "tests/test_m.py::test_generated",
    "tests/test_all_hidden.py::test_x",
    "docs/index.rst::index.rst",
]


def test_group_tests(tmp_path: Path) -> None:
    groups = group_tests(_tree(tmp_path), NODES)
    g = groups.group_of
    assert g["tests/test_m.py::test_param[1]"] == g["tests/test_m.py::test_param[2]"]
    assert (
        g["tests/test_m.py::TestChild::test_inherited"]
        == "tests/test_m.py::TestBase::test_inherited"
    )
    assert (
        g["tests/test_m.py::TestChild::test_child_only"]
        == "tests/test_m.py::TestChild::test_child_only"
    )
    unprunable = set(g.values()) - groups.prunable
    assert unprunable == {"tests/test_m.py::test_generated", "docs/index.rst::index.rst"}
    assert len(groups.members()["tests/test_m.py::test_param"]) == 2


def test_split_keeps_groups_together_and_forces_unprunable_visible(tmp_path: Path) -> None:
    groups = group_tests(_tree(tmp_path), NODES)
    forced = set(groups.group_of.values()) - groups.prunable
    for seed in range(20):
        vis, hid = split_tests(
            NODES, seed=seed, repo_id="r", ratio=0.5, groups=groups.group_of, forced_visible=forced
        )
        assert "tests/test_m.py::test_generated" in vis
        for members in groups.members().values():
            assert set(members) <= set(vis) or set(members) <= set(hid)


def test_strip_hidden_tests(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    hidden = [
        "tests/test_m.py::test_param[2]",
        "tests/test_m.py::TestChild::test_inherited",
        "tests/test_m.py::TestBase::test_inherited",
        "tests/test_m.py::TestOnlyHidden::test_a",
        "tests/test_all_hidden.py::test_x",
    ]
    shipped = strip_hidden_tests(root, NODES, hidden)
    text = (root / "tests" / "test_m.py").read_text()
    assert "def test_param" not in text and "def test_plain" in text
    assert "test_inherited" not in text and "def test_own" in text  # removed from the base class
    assert "class TestOnlyHidden" in text and "def test_a" not in text
    assert not (root / "tests" / "test_all_hidden.py").exists()
    assert (root / "tests" / "helpers.py").exists()
    assert not shipped & set(hidden)
    assert "tests/test_m.py::test_plain" in shipped
    compile(text, "test_m.py", "exec")  # still valid Python


_OVERRIDES = """\
import unittest


class TestBase(unittest.TestCase):
    def test_status(self):
        assert True

    def test_other(self):
        assert True


class TestPackrat(TestBase):
    def test_status(self):
        assert False
"""


def test_overrides_share_the_group_of_the_base_definition(tmp_path: Path) -> None:
    # pyparsing: hiding only an override left the node ID collecting the base method.
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_o.py").write_text(_OVERRIDES)
    nodes = [
        "tests/test_o.py::TestBase::test_other",
        "tests/test_o.py::TestBase::test_status",
        "tests/test_o.py::TestPackrat::test_other",
        "tests/test_o.py::TestPackrat::test_status",
    ]
    g = group_tests(tmp_path, nodes).group_of
    assert (
        g["tests/test_o.py::TestPackrat::test_status"] == "tests/test_o.py::TestBase::test_status"
    )
    hidden = ["tests/test_o.py::TestPackrat::test_status"]
    strip_hidden_tests(tmp_path, nodes, hidden)
    text = (tmp_path / "tests" / "test_o.py").read_text()
    assert "test_status" not in text and "def test_other" in text


def test_build_visible_tree_drops_bytecode(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "tests" / "__pycache__").mkdir()
    (root / "tests" / "__pycache__" / "x.pyc").write_bytes(b"x")
    (root / ".envloom").mkdir()
    build_visible_tree(root, tmp_path / "vis", NODES, ["tests/test_m.py::test_plain"])
    assert not (tmp_path / "vis" / "tests" / "__pycache__").exists()
    assert not (tmp_path / "vis" / ".envloom").exists()
    assert "def test_plain" not in (tmp_path / "vis" / "tests" / "test_m.py").read_text()


def test_repo_asset_version_ignores_bookkeeping() -> None:
    base = minilib_profile()
    rav = repo_asset_version(base)
    assert rav.startswith("ra-") and len(rav) == 15
    same = base.model_copy(
        update={"status": "rejected", "holdout": True, "timings": {"x": 1.0}, "tool_version": "9"}
    )
    assert repo_asset_version(same) == rav
    changed = base.model_copy(update={"artifact_sha256": {"tests_all": "0" * 64}})
    assert repo_asset_version(changed) != rav
    assert set(asset_version_body(base)) == {
        "repo_id",
        "source",
        "visibility",
        "fork",
        "env",
        "split",
        "artifacts",
    }


def test_ensure_images_error_paths() -> None:
    import pytest

    from envloom.errors import SandboxError
    from envloom.onboarding import ensure_env_image, ensure_repo_image
    from envloom.sandbox.local import UnsafeLocalSandbox
    from tests.fakes import MemoryStorage

    storage, sandbox = MemoryStorage(), UnsafeLocalSandbox()
    profile = minilib_profile()
    with pytest.raises(SandboxError, match="no environment"):
        ensure_env_image(storage, sandbox, profile)
    rid = profile.repo_id
    storage.write_bytes(f"repos/{rid}/env/Dockerfile", b"FROM x")
    storage.write_bytes(f"repos/{rid}/fork/a.py", b"")
    env = profile.env.model_copy(update={"env_image_tag": "envloom-wrong"})
    with pytest.raises(SandboxError, match="env image tag"):
        ensure_env_image(storage, sandbox, profile.model_copy(update={"env": env}))
    from envloom.sandbox.base import EnvironmentSpec

    tag = sandbox.build(EnvironmentSpec(dockerfile="FROM x", context_dir=Path())).tag
    env = profile.env.model_copy(update={"env_image_tag": tag})
    with pytest.raises(SandboxError, match="no repo base image"):
        ensure_repo_image(storage, sandbox, profile.model_copy(update={"env": env}))
    storage.write_bytes(f"repos/{rid}/base/Dockerfile", b"FROM y")
    storage.write_bytes(f"repos/{rid}/base/context/a.py", b"")
    env = env.model_copy(update={"repo_image_tag": "envloom-other"})
    with pytest.raises(SandboxError, match="repo image tag"):
        ensure_repo_image(storage, sandbox, profile.model_copy(update={"env": env}))
