"""Shared helpers of the testwrite/reconstruct families and their verifier scripts."""

import json
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from envloom.errors import EnvloomError
from envloom.families._common import cst as cstx
from envloom.families._common.harbor import Resources, TaskFiles, task_toml
from envloom.families._common.repo import (
    is_test_file,
    node_function,
    package_layout,
    read_tree,
    suite_root_dirs,
)
from envloom.families._common.units import withhold_tests
from envloom.families.reconstruct import _verify as rverify
from envloom.families.testwrite import _verify as tverify
from envloom.families.testwrite.rewrite import rewrite_source

JUNIT = """<?xml version="1.0"?><testsuites><testsuite>
<testcase classname="tests.test_a" name="test_x[1]" file="tests/test_a.py" />
<testcase classname="tests.test_a.TestK" name="test_y" file="tests/test_a.py"><failure/></testcase>
<testcase classname="" name="tests.test_b"><error/></testcase>
</testsuite></testsuites>"""


def test_junit_parsing(tmp_path: Path) -> None:
    xml = tmp_path / "j.xml"
    xml.write_text(JUNIT)
    passed, failed = rverify.junit_outcomes(xml)
    assert passed == {"tests/test_a.py::test_x[1]"}
    assert failed == {"tests/test_a.py::TestK::test_y"}
    assert tverify.junit_outcomes(xml)[0] == passed


def test_repo_helpers(tmp_path: Path) -> None:
    (tmp_path / "src/pkg/sub").mkdir(parents=True)
    for rel in ["src/pkg/__init__.py", "src/pkg/sub/__init__.py", "src/pkg/sub/m.py", "top.py"]:
        (tmp_path / rel).write_text("x = 1\n")
    (tmp_path / "src/pkg/__pycache__").mkdir()
    (tmp_path / "src/pkg/__pycache__/m.pyc").write_bytes(b"\0")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/HEAD").write_text("ref")
    tree = read_tree(tmp_path)
    assert sorted(tree) == [
        "src/pkg/__init__.py",
        "src/pkg/sub/__init__.py",
        "src/pkg/sub/m.py",
        "top.py",
    ]
    assert package_layout(["src/pkg/sub/m.py", "top.py"], tree) == (
        ["src/pkg", "top.py"],
        [".", "src"],
    )
    assert is_test_file("tests/helpers.py") and is_test_file("pkg/test_x.py")
    assert is_test_file("conftest.py") and not is_test_file("src/pkg/m.py")
    assert node_function("t/test_a.py::TestK::test_y[a-b]") == ("TestK", "test_y")
    assert suite_root_dirs(["tests/test_a.py::x", "test_top.py::y"]) == ["test_top.py", "tests"]


def test_cst_helpers() -> None:
    src = (
        "class A:\n    def f(self):\n        '''Doc.'''\n        x = 1\n        return x\n"
        "\n\ndef g():\n    return h()\n"
    )
    module = cstx.parse(src)
    assert cstx.is_delegation(cstx.find_function(module, "g"))
    assert not cstx.is_delegation(cstx.find_function(module, "A.f"))
    assert (
        cstx.normalize_code(cstx.body_text(cstx.find_function(module, "A.f"))) == "x = 1 return x"
    )
    deleted = cstx.rewrite_functions(src, {"A.f": lambda n: None})
    assert "class A:\n    pass" in deleted
    with pytest.raises(cstx.CstError):
        cstx.rewrite_functions(src, {"missing": lambda n: n})
    with pytest.raises(cstx.CstError):
        cstx.find_function(module, "nope")
    with pytest.raises(cstx.CstError):
        cstx.parse("def (:\n")
    tests = "def test_a():\n    pass\n\n\nclass TestB:\n    def test_c(self):\n        pass\n"
    assert "test_a" not in cstx.drop_tests(tests, [("test_a",)])
    only = cstx.keep_only_tests(tests, [("test_a",)])
    assert "test_a" in only and "test_c" not in only and "class TestB:\n    pass" in only
    stubs = cstx.signature_stubs(src)
    assert "'''Doc.'''" in stubs and "x = 1" not in stubs and "..." in stubs


def test_rewrite_renames_locals_safely() -> None:
    src = (
        "import os\n\n\ndef f(a, b=2):\n    # comment\n    total = a + b  # trailing\n"
        "    g = lambda: total\n    return f2(x=total), g\n\n\n"
        "def dyn():\n    y = 1\n    return locals()\n"
    )
    out = rewrite_source(src, "full")
    assert "total_1 = a + b" in out and "lambda: total_1" in out
    assert "f2(x=total_1)" in out  # keyword name kept, value renamed
    assert "comment" not in out and "trailing" not in out
    assert "y = 1" in out  # functions using locals() are left alone
    assert rewrite_source(src) == out  # deterministic
    doc = '"""Mod."""\n\n\ndef f():\n    """Doc."""\n'
    assert "Doc." not in rewrite_source(doc, "full") and "pass" in rewrite_source(doc, "full")
    assert "Doc." in rewrite_source(doc, "keep_docstrings")


def test_task_files_reject_escaping_paths(tmp_path: Path) -> None:
    files = TaskFiles()
    with pytest.raises(EnvloomError):
        files.add("../x", "y")
    with pytest.raises(EnvloomError):
        files.add("/abs", "y")
    files.add("a/run.sh", "#!/bin/bash\r\n", executable=True)
    files.write(tmp_path / "t")
    assert (tmp_path / "t/a/run.sh").read_bytes() == b"#!/bin/bash\n"
    assert (tmp_path / "t/a/run.sh").stat().st_mode & 0o777 == 0o755
    toml = task_toml(
        name="o/n",
        description='q"uote',
        keywords=[],
        metadata={"k": "v"},
        artifacts=["/app/x"],
        agent=Resources(),
        verifier=Resources(),
    )
    assert 'description = "q\\"uote"' in toml


def test_reconstruct_verifier_helpers(tmp_path: Path) -> None:
    src = "class A:\n    def f(self):\n        'doc'\n        return 1\n"
    assert rverify.function_dump(src, "A.f") == rverify.function_dump(
        "class A:\n    def f(self):\n        return 1\n", "A.f"
    )
    assert rverify.function_dump(src, "A.g") is None
    assert rverify.function_dump(src, "A.f.x") is None
    assert rverify.function_dump("def (", "f") is None
    assert rverify.function_dump(None, "f") is None
    # A missing bundle is an infrastructure error, reported per contract.
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "spec.json").write_text(
        json.dumps(
            {
                "reward_mode": "binary",
                "infra_error_reward": 0.0,
                "units": [{"unit_id": "u-000000000000"}],
                "packages": ["p"],
            }
        )
    )
    result = rverify.verify(tmp_path / "app", tests)
    assert result["infra_error"] is True and result["units"][0]["outcome"] == "error"
    assert result["infra_error_kind"] == "verifier_crash"
    rverify.write_outputs(tmp_path / "logs", result)
    assert (tmp_path / "logs/reward.txt").read_text() == "0.0\n"
    assert (
        rverify.main(
            ["--app", str(tmp_path), "--tests", str(tests), "--logs", str(tmp_path / "l2")]
        )
        == 0
    )


def test_testwrite_verifier_helpers(tmp_path: Path) -> None:
    unit = {"line_start": 2, "line_end": 2, "original": "b\n", "replacement": "B\n"}
    assert tverify.apply_mutant("a\nb\n", unit) == "a\nB\n"
    assert tverify.apply_mutant("a\nc\n", unit) is None
    (tmp_path / "test_x.py").write_text("import hashlib\nopen('m.py')\n")
    assert tverify.static_flags(tmp_path) == ["hashing", "py_file_access"]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "spec.json").write_text(
        json.dumps(
            {
                "reward_mode": "fraction",
                "output_dir": "t",
                "units": [{"unit_id": "u-000000000000"}],
            }
        )
    )
    result = tverify.verify(tmp_path / "app", tests)
    assert result["infra_error"] is True and result["infra_error_kind"] == "verifier_crash"
    assert (
        tverify.main(["--app", str(tmp_path), "--tests", str(tests), "--logs", str(tmp_path / "l")])
        == 0
    )
    assert json.loads((tmp_path / "l/reward.json").read_text())["infra_error"] == 1.0


def test_reconstruct_grading_rules(tmp_path: Path) -> None:
    pristine, app = tmp_path / "p", tmp_path / "a"
    for root, body in ((pristine, "return 1"), (app, "return 1")):
        (root / "m").mkdir(parents=True)
        (root / "m/x.py").write_text(f"def f():\n    {body}\n\n\ndef g():\n    return 2\n")
    spec = {
        "tests_all": ["t::a", "t::b", "t::c", "t::d"],
        "units": [
            {
                "unit_id": "u1",
                "file": "m/x.py",
                "qualname": "f",
                "killing_tests": ["t::a", "t::b"],
                "graded_tests": ["t::a"],
            },
            {
                "unit_id": "u2",
                "file": "m/x.py",
                "qualname": "g",
                "killing_tests": ["t::c"],
                "graded_tests": ["t::c"],
            },
            {
                "unit_id": "u3",
                "file": "m/x.py",
                "qualname": "h",
                "killing_tests": ["t::b"],
                "graded_tests": ["t::b"],
            },
        ],
    }
    units, regressions = rverify.grade(spec, {"t::c"}, app, pristine)
    outcome = {u["unit_id"]: (u["outcome"], u["evidence"]["rule"]) for u in units}
    # u1 fails its tests but is AST-identical; u3 is unsolved and explains t::b; t::d regressed.
    assert outcome == {
        "u1": ("solved", "ast_equal"),
        "u2": ("solved", "tests"),
        "u3": ("unsolved", "tests"),
    }
    assert regressions == ["t::a", "t::d"]


def test_verifier_artifact_scrubbing(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "__pycache__").mkdir(parents=True)
    (src / ".git").mkdir()
    for name in ("m.py", "conftest.py", "evil.pth", "__pycache__/m.pyc", ".git/HEAD"):
        (src / name).write_text("x")
    for mod in (rverify, tverify):
        out = tmp_path / mod.__name__
        mod.copy_tree(src, out)
        assert sorted(p.name for p in out.rglob("*")) == ["conftest.py", "evil.pth", "m.py"]
        assert sorted(mod.scrub(out)) == ["conftest.py", "evil.pth"]
        assert sorted(p.name for p in out.rglob("*")) == ["m.py"]
        assert mod.scrub(out / "missing") == []
    assert tverify.run_is_green({"timed_out": False, "failed": set(), "exit_code": 5})
    assert not tverify.run_is_green({"timed_out": False, "failed": set(), "exit_code": 2})


def test_entry_points_register_both_families() -> None:
    from envloom.families.registry import clear_registry, get_family, load_entry_point_families

    clear_registry()
    try:
        assert {"reconstruct", "testwrite"} <= set(load_entry_point_families())
        assert get_family("testwrite").name == "testwrite"
    finally:
        clear_registry()


def test_every_pytest_runner_sets_import_roots_without_ini(tmp_path: Path) -> None:
    # pytest < 8 crashes on ``-o pythonpath=`` when the repository has no pytest ini section;
    # every runner therefore puts the import roots on sys.path itself (src layout, no ini here).
    from envloom.materialize import verifier_kit as kit

    repo = tmp_path / "repo"
    (repo / "src" / "pkgx").mkdir(parents=True)
    (repo / "src" / "pkgx" / "__init__.py").write_text("VALUE = 3\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_v.py").write_text(
        "from pkgx import VALUE\n\ndef test_v():\n    assert VALUE == 3\n"
    )
    node = "tests/test_v.py::test_v"
    spec = {"pythonpath": "src", "per_test_timeout_s": 10, "total_timeout_s": 60}

    assert kit.run_pytest(repo, [node], pythonpath=["src"])["outcomes"] == {node: "passed"}
    assert node in rverify.run_pytest(repo, [node], spec)["passed"]
    assert tverify.run_pytest(repo, [node], spec, 60.0, [])["exit_code"] == 0


def test_reconstruct_verifier_survives_uncollectable_modules(tmp_path: Path) -> None:
    # A module that fails at collection (missing submodule data) must not abort the whole run.
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    pass\n")
    (repo / "tests" / "test_data.py").write_text("open('missing/data.txt')\n")
    spec = {"pythonpath": ".", "per_test_timeout_s": 10, "total_timeout_s": 60}
    run = rverify.run_pytest(repo, ["tests"], spec)
    assert run["passed"] == {"tests/test_ok.py::test_ok"}


def test_reconstruct_verifier_runs_only_the_known_suite(tmp_path: Path) -> None:
    # Suite files can hold tests onboarding never ran (stress parametrizations); they must not run.
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_s.py").write_text(
        "import pytest\n\ndef test_known():\n    pass\n\n"
        "@pytest.mark.parametrize('i', range(3))\ndef test_stress(i):\n    pass\n"
    )
    spec = {"pythonpath": ".", "per_test_timeout_s": 10, "total_timeout_s": 60}
    run = rverify.run_pytest(repo, ["tests/test_s.py"], spec, ["tests/test_s.py::test_known"])
    assert run["passed"] == {"tests/test_s.py::test_known"}


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="per-test timeout needs SIGALRM")
@pytest.mark.parametrize("module", [rverify, tverify])
def test_family_verifiers_time_out_looping_tests(
    tmp_path: Path, module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without pytest-timeout the bootstrap's SIGALRM plugin fails a hanging test after the limit.
    monkeypatch.setattr(module, "_builtin_timeout", lambda _: "1")
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_loop.py").write_text(
        "def test_loop():\n    while True:\n        pass\n\ndef test_ok():\n    pass\n"
    )
    spec = {"pythonpath": ".", "per_test_timeout_s": 1, "total_timeout_s": 60}
    start = time.monotonic()
    if module is rverify:
        passed = module.run_pytest(repo, ["tests"], spec)["passed"]
    else:
        passed = module.run_pytest(repo, ["tests"], spec, 60.0, [])["passed"]
    assert set(passed) == {"tests/test_loop.py::test_ok"}
    assert time.monotonic() - start < 30


@pytest.mark.parametrize("module", [rverify, tverify])
def test_junit_node_ids_come_from_classname(tmp_path: Path, module: Any) -> None:
    # unittest methods inherited from a package base class report that class's file in xunit1
    # ``file``; the node ID must still name the test module (Python-Markdown's legacy tests).
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_legacy.py").write_text("")
    xml = tmp_path / "j.xml"
    xml.write_text(
        '<testsuites><testsuite><testcase classname="tests.test_legacy.TestBasic" '
        'name="test_x" file="pkg/test_tools.py"/></testsuite></testsuites>'
    )
    passed, failed = module.junit_outcomes(xml, tmp_path)
    assert passed == {"tests/test_legacy.py::TestBasic::test_x"} and not failed


def test_withholding_an_inherited_test_removes_it_from_its_base_class() -> None:
    # dateutil: TZICalTest inherits its fold tests from TzFoldMixin in the same module.
    source = (
        "class Mixin:\n    def test_fold(self):\n        pass\n\n"
        "class TestA(Mixin):\n    def test_own(self):\n        pass\n"
    )
    tree = {"tests/test_m.py": (source.encode(), False)}
    out = withhold_tests(tree, {"tests/test_m.py::TestA::test_fold"})
    text = out["tests/test_m.py"][0].decode()
    assert "test_fold" not in text and "test_own" in text


def test_keep_only_tests_treats_unittest_run_test_as_a_test() -> None:
    source = (
        "import unittest\n\nclass TestA(unittest.TestCase):\n    def runTest(self):\n"
        "        pass\n\nclass TestB(unittest.TestCase):\n    def test_b(self):\n        pass\n"
    )
    out = cstx.keep_only_tests(source, {("TestB", "test_b")})
    assert "runTest" not in out and "def test_b" in out
