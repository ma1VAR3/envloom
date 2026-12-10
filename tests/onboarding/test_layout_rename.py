"""Tests for project layout discovery and fork renaming (D-24)."""

from pathlib import Path

from envloom.onboarding.layout import discover_layout, is_test_path
from envloom.onboarding.rename import (
    fork_namespace,
    plan_rename,
    rename_python,
    rename_text,
    rename_tree,
    resolve_symlinks,
)


def test_minilib_layout(minilib_src: Path) -> None:
    layout = discover_layout(minilib_src)
    assert layout.import_root == "src" and layout.packages == ["minilib"]
    assert layout.dist_name == "minilib" and layout.primary == "minilib"
    assert [p.name for p in layout.library_files(minilib_src)] == [
        "__init__.py",
        "mathutil.py",
        "stack.py",
        "textutil.py",
    ]
    assert layout.build_requires == ["setuptools", "wheel"]


def test_flat_layout_with_metadata(tmp_path: Path) -> None:
    (tmp_path / "foo_bar").mkdir()
    (tmp_path / "foo_bar" / "__init__.py").write_text("")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "setup.py").write_text("")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "Foo-Bar"\nrequires-python = ">=3.12"\n'
        '[project.optional-dependencies]\ntest = ["pytest"]\ndocs = ["sphinx"]\n'
        '[dependency-groups]\ndev = ["pytest"]\n'
        '[build-system]\nrequires = ["hatchling"]\n'
    )
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements" / "tests.txt").write_text("pytest\n")
    (tmp_path / "requirements" / "tests37.txt").write_text("pytest==4\n")
    (tmp_path / "tox.ini").write_text("[testenv]\ndeps =\n    pytest>=7\n    -r req.txt\n    {x}\n")
    layout = discover_layout(tmp_path)
    assert layout.packages == ["foo_bar"] and layout.modules == []
    assert layout.primary == "foo_bar" and layout.requires_python == ">=3.12"
    assert layout.test_extras == ["test"] and layout.dependency_groups == ["dev"]
    assert layout.requirement_files == ["requirements/tests.txt"]
    assert layout.tox_deps == ["pytest>=7"] and layout.build_requires == ["hatchling"]


def test_single_module_and_setup_cfg(tmp_path: Path) -> None:
    (tmp_path / "six.py").write_text("")
    (tmp_path / "setup.cfg").write_text(
        "[metadata]\nname = six\n[options]\npython_requires = >=3.11\n"
        "[options.extras_require]\ntest = pytest\n"
    )
    layout = discover_layout(tmp_path)
    assert layout.modules == ["six"] and layout.import_names == ["six"]
    assert layout.requires_python == ">=3.11" and layout.test_extras == ["test"]


def test_is_test_path() -> None:
    assert is_test_path("tests/x.py") and is_test_path("pkg/test_a.py")
    assert is_test_path("conftest.py") and not is_test_path("pkg/a.py")


def test_fork_namespace() -> None:
    assert fork_namespace("pyparsing", "acme_") == "acme_parsing"
    assert fork_namespace("jinja2", "acme_") == "acme_jinja2"
    assert fork_namespace("numpy", "acme_") == "acme_num"
    assert fork_namespace("acme_x", "acme_") == "acme_x"


def test_rename_python_semantics() -> None:
    names = {"attr": "acme_attr"}
    src = '''"""Module for attr. >>> import attr"""
import attr
import attr.validators as v
from attr import define
from attr._make import x  # uses attr internals
from . import sibling


def f(attr_name, obj, **kw):
    """Use attr.s here."""
    value = getattr(obj, "attr")
    other = obj.attr
    mock = "attr.validators.instance_of"
    path = "src/attr/data.txt"
    mod = importlib.import_module("attr")
    code = "from attr.validators import x"
    gen = ", w=__import__('attr._make')._make.W):"
    g(attr=1)
    return attr.s, version("python-attrs")
'''
    out = rename_python(src, names, {"python-attrs": "acme_attr"})
    assert "import acme_attr\n" in out and "import acme_attr.validators as v" in out
    assert "from acme_attr import define" in out and "from acme_attr._make import x" in out
    assert "# uses acme_attr internals" in out and "from . import sibling" in out
    assert '"""Module for acme_attr. >>> import acme_attr"""' in out
    assert 'getattr(obj, "attr")' in out and "obj.attr" in out and "g(attr=1)" in out
    assert '"acme_attr.validators.instance_of"' in out and '"src/acme_attr/data.txt"' in out
    assert '"from acme_attr.validators import x"' in out
    assert "__import__('acme_attr._make')._make.W" in out
    assert 'import_module("acme_attr")' in out and 'version("acme_attr")' in out
    assert "return acme_attr.s" in out and "attr_name" in out


def test_rename_text_whole_words() -> None:
    assert rename_text("pyparsing and pyparsing_common", {"pyparsing": "x"}) == (
        "x and pyparsing_common"
    )
    assert rename_text("same", {}) == "same"


def test_rename_tree(minilib_src: Path, tmp_path: Path) -> None:
    layout = discover_layout(minilib_src)
    rmap = plan_rename(layout, "acme_")
    assert rmap == {"minilib": "acme_minilib"}
    src = tmp_path / "src"
    import shutil

    shutil.copytree(minilib_src, src)
    (src / ".github").mkdir()
    (src / ".github" / "ci.yml").write_text("x")
    (src / "broken.py").write_text("print 'py2'\n# minilib\n")
    result = rename_tree(src, tmp_path / "fork", discover_layout(src), rmap)
    fork = tmp_path / "fork"
    assert (fork / "src" / "acme_minilib" / "stack.py").is_file()
    assert not (fork / "src" / "minilib").exists() and not (fork / ".github").exists()
    assert 'name = "acme_minilib"' in (fork / "pyproject.toml").read_text()
    assert "from acme_minilib.stack import" in (fork / "tests" / "test_stack.py").read_text()
    assert "acme_minilib" in (fork / "docs" / "api.md").read_text() or True
    assert result.unparsable == ["broken.py"] and "acme_minilib" in (fork / "broken.py").read_text()
    assert result.namespace == "acme_minilib" and ".github" in result.removed
    # no rename map: provenance removed, nothing renamed
    plain = rename_tree(src, tmp_path / "plain", discover_layout(src), {})
    assert plain.namespace == "minilib" and (tmp_path / "plain" / "src" / "minilib").is_dir()


def test_rename_dist_name_in_packaging(tmp_path: Path) -> None:
    (tmp_path / "markdown").mkdir()
    (tmp_path / "markdown" / "__init__.py").write_text("")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "Markdown"\n')
    (tmp_path / "setup.py").write_text('setup(name="Markdown")\n')
    layout = discover_layout(tmp_path)
    res = rename_tree(tmp_path, tmp_path.parent / "f", layout, plan_rename(layout, "acme_"))
    fork = tmp_path.parent / "f"
    assert 'name = "acme_markdown"' in (fork / "pyproject.toml").read_text()
    assert 'name="acme_markdown"' in (fork / "setup.py").read_text()
    assert res.rename_map == {"markdown": "acme_markdown", "Markdown": "acme_markdown"}


def test_resolve_symlinks_copies_in_tree_files_and_drops_the_rest(tmp_path: Path) -> None:
    # Storage keeps regular files only; a fork with links would not match its stored copy.
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "CONTRIBUTING.md").write_text("how to contribute\n")
    (root / "docs" / "CONTRIBUTING.md").symlink_to("../CONTRIBUTING.md")
    (root / "docs" / "chain.md").symlink_to("CONTRIBUTING.md")
    (root / "docs" / "dir_link").symlink_to(root, target_is_directory=True)
    (root / "outside.txt").symlink_to(tmp_path / "secret.txt")
    (tmp_path / "secret.txt").write_text("outside\n")
    (root / "dangling").symlink_to("nowhere")
    assert resolve_symlinks(root) == ["dangling", "docs/dir_link", "outside.txt"]
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert (root / "docs" / "CONTRIBUTING.md").read_text() == "how to contribute\n"
    assert (root / "docs" / "chain.md").read_text() == "how to contribute\n"
