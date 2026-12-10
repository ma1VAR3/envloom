"""Tests for the standalone verifier kit (pytest runs, fingerprints, patches, overlays, verify)."""

import hashlib
import json
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from envloom.materialize import verifier_kit as kit

MINILIB = Path(__file__).parents[1] / "fixtures" / "repos" / "minilib"
CLAMP_TESTS = [
    "tests/test_mathutil.py::test_clamp_high",
    "tests/test_mathutil.py::test_clamp_low",
]


def test_junit_key_mangles_like_pytest() -> None:
    assert kit.junit_key("tests/test_a.py::test_x") == ("tests.test_a", "test_x")
    assert kit.junit_key("tests/test_a.py::TestC::test_y[1-a/b]") == (
        "tests.test_a.TestC",
        "test_y[1-a/b]",
    )


def test_parse_junit_keeps_worst_outcome(tmp_path: Path) -> None:
    xml = tmp_path / "j.xml"
    xml.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="m" name="a"/>'
        '<testcase classname="m" name="a"><error message="teardown"/></testcase>'
        '<testcase classname="m" name="b"><failure/></testcase>'
        '<testcase classname="m" name="c"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )
    assert kit.parse_junit(xml) == {
        ("m", "a"): "error",
        ("m", "b"): "failed",
        ("m", "c"): "skipped",
    }


def test_run_pytest_outcomes_and_import_failure(tmp_path: Path) -> None:
    repo = shutil.copytree(MINILIB, tmp_path / "repo")
    ok = kit.run_pytest(repo, CLAMP_TESTS, pythonpath=["src", "."])
    assert ok["status"] == "ok" and set(ok["outcomes"].values()) == {"passed"}
    (repo / "src/minilib/mathutil.py").write_text("raise ImportError('boom')\n")
    by_id = kit.run_pytest(repo, CLAMP_TESTS, pythonpath=["src", "."])
    assert set(by_id["outcomes"].values()) == {"missing"}
    by_file = kit.run_pytest(repo, CLAMP_TESTS, pythonpath=["src", "."], select_files=True)
    # Selecting files keeps pytest's exit code ordinary (collection error), not a usage error.
    assert by_file["status"] == "ok" and by_file["exit_code"] in (1, 2)
    assert set(by_file["outcomes"].values()) == {"missing"}


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="per-test timeout needs SIGALRM")
def test_run_pytest_times_out_looping_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "_has_pytest_timeout", lambda: False)
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests/test_loop.py").write_text(
        "def test_loop():\n    while True:\n        pass\n\n\ndef test_ok():\n    assert True\n"
    )
    ids = ["tests/test_loop.py::test_loop", "tests/test_loop.py::test_ok"]
    start = time.monotonic()
    out = kit.run_pytest(repo, ids, pythonpath=["."], per_test_timeout_s=1, total_timeout_s=60)
    assert time.monotonic() - start < 30
    assert out["status"] == "ok"
    assert out["outcomes"] == {ids[0]: "failed", ids[1]: "passed"}


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="per-test timeout needs SIGALRM")
def test_run_pytest_stops_at_first_timeout_at_build_time(tmp_path: Path) -> None:
    # Build runs reject a hanging candidate anyway: the session ends at the first timeout, even
    # when pytest-timeout is installed, instead of running every covering test into the limit.
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    loops = "".join(f"def test_loop{i}():\n    while True:\n        pass\n\n\n" for i in range(5))
    (repo / "tests/test_loop.py").write_text(loops)
    ids = [f"tests/test_loop.py::test_loop{i}" for i in range(5)]
    start = time.monotonic()
    out = kit.run_pytest(
        repo, ids, pythonpath=["."], per_test_timeout_s=1, total_timeout_s=60, stop_on_timeout=True
    )
    assert time.monotonic() - start < 4
    assert out["status"] == "timeout"


def test_run_batch_restores_overlays(tmp_path: Path) -> None:
    repo = shutil.copytree(MINILIB, tmp_path / "repo")
    before = (repo / "src/minilib/mathutil.py").read_text()
    job: dict[str, Any] = {
        "pythonpath": ["src"],
        "runs": [
            {"id": "clean", "tests": CLAMP_TESTS},
            {
                "id": "broken",
                "overlay": {
                    "src/minilib/mathutil.py": before.replace("return low", "return high"),
                    "src/minilib/new.py": "X = 1\n",
                },
                "tests": CLAMP_TESTS,
            },
        ],
    }
    out = kit.run_batch(job, repo)["runs"]
    assert set(out["clean"]["outcomes"].values()) == {"passed"}
    assert out["broken"]["outcomes"]["tests/test_mathutil.py::test_clamp_low"] == "failed"
    assert (repo / "src/minilib/mathutil.py").read_text() == before
    assert not (repo / "src/minilib/new.py").exists()


def test_fingerprints_ignore_formatting_and_decorators() -> None:
    a = "class C:\n    @dec\n    def m(self, x):\n        return x + 1  # c\n"
    b = "class C:\n    def m(self,x):\n        return (x + 1)\n"
    assert kit.function_fingerprint(a, "C.m") == kit.function_fingerprint(b, "C.m")
    assert kit.function_fingerprint(a, "C.missing") is None
    assert kit.function_fingerprint("def (", "f") is None
    text = "    def m(self, x):\n        return x + 1\n"
    assert kit.text_fingerprint(text) == kit.function_fingerprint(a, "C.m")
    assert kit.text_fingerprint("") is None
    nested = "def o():\n    def i():\n        return 1\n    return i\n"
    assert kit.function_fingerprint(nested, "o.<locals>.i") is not None


def test_apply_unified_diff(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\ny = 2\nz = 3")
    patch = (
        "--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n x = 1\n-y = 2\n+y = 20\n z = 3\n"
        "\\ No newline at end of file\n"
    )
    assert kit.apply_unified_diff(patch, tmp_path) == ["a.py"]
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 20\nz = 3"
    with pytest.raises(ValueError, match="does not apply"):
        kit.apply_unified_diff("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-nope\n+x\n", tmp_path)


def _manifest(tmp_path: Path, files: dict[str, bytes], delete: list[str]) -> Path:
    overlay = tmp_path / "overlay"
    for rel, data in files.items():
        (overlay / rel).parent.mkdir(parents=True, exist_ok=True)
        (overlay / rel).write_bytes(data)
    manifest = {
        "files": [
            {"path": p, "sha256": hashlib.sha256(d).hexdigest(), "mode": 0o644}
            for p, d in sorted(files.items())
        ],
        "delete": delete,
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "overlay.json"
    path.write_text(json.dumps(manifest))
    return path


def test_apply_overlay(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/a.py").write_text("old")
    (root / "gone").mkdir()
    (root / "gone/x").write_text("x")
    (root / "old.txt").write_text("x")
    manifest = _manifest(tmp_path, {"pkg/a.py": b"new", "pkg/b.py": b"b"}, ["gone", "old.txt"])
    assert kit.apply_overlay(manifest, tmp_path / "overlay", root) == ["pkg/a.py", "pkg/b.py"]
    assert (root / "pkg/a.py").read_text() == "new"
    assert not (root / "gone").exists() and not (root / "old.txt").exists()
    (tmp_path / "overlay/pkg/a.py").write_text("tampered")
    with pytest.raises(ValueError, match="sha256"):
        kit.apply_overlay(manifest, tmp_path / "overlay", root)
    bad = _manifest(tmp_path / "b", {}, ["../escape"])
    with pytest.raises(ValueError, match="escapes"):
        kit.apply_overlay(bad, tmp_path / "b/overlay", root)


def _config(**update: Any) -> dict[str, Any]:
    clean = (MINILIB / "src/minilib/mathutil.py").read_text()
    clamp = clean[clean.index("def clamp") : clean.index("def mean")].rstrip("\n") + "\n"
    config: dict[str, Any] = {
        "package_dir": "src/minilib",
        "pythonpath": ["src", "."],
        "tests": [*CLAMP_TESTS, "tests/test_mathutil.py::test_mean"],
        "reward_mode": "binary",
        "units": [
            {
                "unit_id": "u-000000000001",
                "kind": "bug",
                "file": "src/minilib/mathutil.py",
                "qualname": "clamp",
                "killing_tests": ["tests/test_mathutil.py::test_clamp_low"],
                "watch_tests": [],
                "clean_source": clamp,
                "shipped_source": clamp.replace("return low", "return high"),
            }
        ],
        "visible_test_hashes": {
            "tests/test_mathutil.py": hashlib.sha256(
                (MINILIB / "tests/test_mathutil.py").read_bytes()
            ).hexdigest()
        },
    }
    config.update(update)
    return config


def _layout(tmp_path: Path, buggy: bool) -> tuple[Path, Path, Path]:
    base = shutil.copytree(MINILIB, tmp_path / "base")
    app = shutil.copytree(MINILIB, tmp_path / "app")
    if buggy:
        p = app / "src/minilib/mathutil.py"
        p.write_text(p.read_text().replace("return low", "return high", 1))
    tests = tmp_path / "tests"
    tests.mkdir()
    return base, app, tests


def test_verify_nop_and_fixed(tmp_path: Path) -> None:
    base, app, tests = _layout(tmp_path / "nop", buggy=True)
    out = kit.verify(_config(), app, tests, base)
    assert out["reward"] == 0.0 and out["units"][0]["outcome"] == "unsolved"
    assert out["regressions"]["count"] == 0
    assert out["signals"]["tests_modified"] is False
    base, app, tests = _layout(tmp_path / "fixed", buggy=False)
    (app / "src/minilib/conftest.py").write_text("raise SystemExit\n")
    out = kit.verify(_config(), app, tests, base)
    assert out["reward"] == 1.0 and out["units"][0]["evidence"]["rule"] == "tests"
    assert out["signals"]["stripped_files"] == ["src/minilib/conftest.py"]


def test_verify_regression_and_fraction_mode(tmp_path: Path) -> None:
    base, app, tests = _layout(tmp_path, buggy=False)
    p = app / "src/minilib/mathutil.py"
    p.write_text(p.read_text().replace("return total / len(values)", "return 0"))
    (app / "tests/test_mathutil.py").write_text("# edited by agent\n")
    config = _config(reward_mode="fraction", fraction_regression_penalty=0.25)
    out = kit.verify(config, app, tests, base)
    assert out["regressions"]["tests"] == ["tests/test_mathutil.py::test_mean"]
    assert out["reward"] == 0.75
    assert out["signals"]["tests_modified"] is True


def test_verify_infra_kinds(tmp_path: Path) -> None:
    base, app, tests = _layout(tmp_path, buggy=True)
    shutil.rmtree(app / "src/minilib")
    out = kit.verify(_config(), app, tests, base)
    assert out["infra_error"] and out["infra_error_kind"] == "missing_output"
    assert out["units"][0]["outcome"] == "error"
    _, app2, tests2 = _layout(tmp_path / "b", buggy=True)
    out = kit.verify(_config(), app2, tests2, tmp_path / "nope")
    assert out["infra_error_kind"] == "verifier_crash"
    assert out["infra_error_kind"] in kit.INFRA_ERROR_KINDS


def test_verify_ast_equal_rule_and_decoy(tmp_path: Path) -> None:
    base, app, tests = _layout(tmp_path, buggy=False)
    config = _config()
    unit = config["units"][0]
    # Killing test fails for another reason, but the function equals the clean version.
    unit["killing_tests"] = ["tests/test_mathutil.py::test_mean"]
    p = app / "src/minilib/mathutil.py"
    p.write_text(p.read_text().replace("return total / len(values)", "return 0"))
    decoy = dict(unit, unit_id="u-000000000002", kind="decoy", killing_tests=[])
    decoy["watch_tests"] = ["tests/test_mathutil.py::test_mean"]
    decoy["qualname"] = "clamp"
    config["units"].append(decoy)
    out = kit.verify(config, app, tests, base)
    outcomes = {u["unit_id"]: (u["outcome"], u["evidence"]["rule"]) for u in out["units"]}
    assert outcomes["u-000000000001"] == ("solved", "ast_equal")
    assert outcomes["u-000000000002"] == ("solved", "ast_equal")


def test_verify_main_writes_reward_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base, app, tests = _layout(tmp_path, buggy=True)
    (tests / "verifier_config.json").write_text(json.dumps(_config()))
    log = tmp_path / "logs"
    monkeypatch.setenv("ENVLOOM_APP_DIR", str(app))
    monkeypatch.setenv("ENVLOOM_TESTS_DIR", str(tests))
    monkeypatch.setenv("ENVLOOM_LOG_DIR", str(log))
    monkeypatch.setenv("ENVLOOM_BASE_DIR", str(base))
    assert kit.main(["verify"]) == 0
    assert (log / "reward.txt").read_text() == "0.0\n"
    named = json.loads((log / "reward.json").read_text())
    assert named == {
        "fraction": 0.0,
        "infra_error": 0.0,
        "regressions": 0.0,
        "reward": 0.0,
        "unit/u-000000000001": 0.0,
    }
    # A crashing grader still writes an infra-error result.
    (tests / "verifier_config.json").write_text(json.dumps({"units": [{"unit_id": "u-x"}]}))
    assert kit.main(["verify"]) == 0
    units = json.loads((log / "units.json").read_text())
    assert units["infra_error_kind"] == "verifier_crash"
    assert kit.main(["bogus"]) == 2


def test_run_pytest_runs_exactly_the_requested_tests(tmp_path: Path) -> None:
    # Files can hold tests onboarding never ran (click: thousands of stress parametrizations);
    # only the requested node IDs may execute.
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests/test_mix.py").write_text(
        "import pytest\n\n\ndef test_a():\n    pass\n\n\n"
        "@pytest.mark.parametrize('n', range(3))\ndef test_p(n):\n    pass\n\n\n"
        "def test_hang():\n    while True:\n        pass\n"
    )
    ids = ["tests/test_mix.py::test_a", "tests/test_mix.py::test_p[1]"]
    start = time.monotonic()
    out = kit.run_pytest(repo, ids, pythonpath=["."], per_test_timeout_s=60, total_timeout_s=30)
    assert time.monotonic() - start < 20
    assert out["status"] == "ok" and out["outcomes"] == dict.fromkeys(ids, "passed")
