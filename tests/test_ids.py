"""Tests for canonical JSON and identifier construction (docs/02 §2, D-10)."""

import math
from pathlib import Path

import pytest

from envloom.ids import (
    canonical_json,
    make_packet_id,
    make_repo_asset_version,
    make_repo_id,
    make_session_id,
    make_task_id,
    make_unit_id,
    make_variant_id,
    slugify,
)


def test_canonical_json_is_order_independent_and_compact() -> None:
    a = canonical_json({"b": 1, "a": [1, 2.5, "x"], "c": {"z": None, "y": True}})
    b = canonical_json({"c": {"y": True, "z": None}, "a": [1, 2.5, "x"], "b": 1})
    assert a == b
    assert a == b'{"a":[1,2.5,"x"],"b":1,"c":{"y":true,"z":null}}'


def test_canonical_json_keeps_unicode_and_rejects_nan() -> None:
    assert canonical_json({"k": "é"}) == '{"k":"é"}'.encode()
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})


def test_slugify() -> None:
    assert slugify("Python-Markdown") == "python-markdown"
    assert slugify("  Foo__Bar  ") == "foo-bar"
    assert slugify("!!!") == "repo"


def test_repo_and_unit_ids_have_spec_formats() -> None:
    rid = make_repo_id("pyparsing", "https://x/y", "3.3.3", "a" * 64)
    assert rid.startswith("r-pyparsing-") and len(rid.split("-")[-1]) == 8
    rav = make_repo_asset_version({"k": 1}, "onboard-1")
    assert rav.startswith("ra-") and len(rav) == 15
    uid = make_unit_id(rav, "bugfix", {"patch": "p"})
    assert uid.startswith("u-") and len(uid) == 14
    assert make_unit_id(rav, "bugfix", {"patch": "p"}) == uid
    assert make_unit_id(rav, "bugfix", {"patch": "q"}) != uid


def test_variant_id_ignores_unit_order_and_duplicates() -> None:
    a = make_variant_id("ra-1", "bugfix", "1", ["u-b", "u-a"], {"hint_level": 0})
    b = make_variant_id("ra-1", "bugfix", "1", ["u-a", "u-b", "u-a"], {"hint_level": 0})
    c = make_variant_id("ra-1", "bugfix", "1", ["u-a", "u-b"], {"hint_level": 1})
    assert a == b != c
    assert a.startswith("vs-") and len(a) == 19


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def test_task_id_is_content_addressed(tmp_path: Path) -> None:
    files = {"instruction.md": "fix it", "tests/test.sh": "echo 1", "task.toml": "x=1"}
    _write_tree(tmp_path / "a", files)
    _write_tree(tmp_path / "b", dict(reversed(list(files.items()))))
    (tmp_path / "b" / "__pycache__").mkdir()
    (tmp_path / "b" / "__pycache__" / "junk.pyc").write_text("volatile")
    assert make_task_id(tmp_path / "a") == make_task_id(tmp_path / "b")

    (tmp_path / "b" / "instruction.md").write_text("fix it!")
    assert make_task_id(tmp_path / "a") != make_task_id(tmp_path / "b")


def test_task_id_depends_on_paths_not_just_bytes(tmp_path: Path) -> None:
    _write_tree(tmp_path / "a", {"x.txt": "same"})
    _write_tree(tmp_path / "b", {"y.txt": "same"})
    assert make_task_id(tmp_path / "a") != make_task_id(tmp_path / "b")


def test_packet_id() -> None:
    assert make_packet_id("Eval V1", "0123456789abcdef" * 4) == "p-eval-v1-0123456789ab"


def test_session_id_is_ulid_and_time_sortable() -> None:
    s1 = make_session_id(timestamp_ms=1_000, randomness=b"\x00" * 10)
    s2 = make_session_id(timestamp_ms=2_000, randomness=b"\xff" * 10)
    assert s1.startswith("s-") and len(s1) == 28
    assert s1 < s2
    assert make_session_id(timestamp_ms=5, randomness=b"\x01" * 10) == make_session_id(
        timestamp_ms=5, randomness=b"\x01" * 10
    )
    with pytest.raises(ValueError):
        make_session_id(randomness=b"short")
