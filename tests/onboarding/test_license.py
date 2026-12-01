"""Tests for license detection (docs/03 step 2)."""

from pathlib import Path

from envloom.onboarding.license import _is_permissive, detect_license

MIT = "Permission is hereby granted, free of charge, to any person obtaining a copy of this"
BSD3 = (
    "Redistribution and use in source and binary forms, with or without modification ... "
    "Neither the name of the copyright holder"
)


def test_detects_from_files(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text(MIT)
    info = detect_license(tmp_path)
    assert (info.spdx, info.permissive, info.files) == ("MIT", True, ["LICENSE"])


def test_gpl_is_not_permissive(tmp_path: Path) -> None:
    (tmp_path / "COPYING").write_text("GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007")
    info = detect_license(tmp_path)
    assert info.spdx == "GPL-3.0" and not info.permissive


def test_metadata_and_dual_licenses(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text(f"Apache License\nVersion 2.0\n\n{BSD3}")
    (tmp_path / "pyproject.toml").write_text('[project]\nlicense = "Apache-2.0 OR BSD-3-Clause"\n')
    info = detect_license(tmp_path)
    assert info.spdx == "Apache-2.0 OR BSD-3-Clause" and info.permissive
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nclassifiers = ["License :: OSI Approved :: MIT License"]\n'
    )
    (tmp_path / "LICENSE").unlink()
    assert detect_license(tmp_path).spdx == "MIT"


def test_unknown(tmp_path: Path) -> None:
    info = detect_license(tmp_path)
    assert info.spdx == "NOASSERTION" and not info.permissive and info.notes


def test_expression_logic() -> None:
    assert _is_permissive("MIT OR GPL-3.0")
    assert not _is_permissive("MIT AND GPL-3.0")
    assert _is_permissive("(MIT AND BSD-3-Clause)")
