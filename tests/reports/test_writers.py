import json
from pathlib import Path

from envloom.reports import (
    onboarding_report,
    write_asset_reports,
    write_onboarding_reports,
    write_report_files,
)
from tests.fakes import MINILIB_REPO_ID, MemoryCatalog, MemoryStorage
from tests.reports.data import OTHER_REPO_ID, other_profile, pool_units, profile_with_checks


def _catalog() -> MemoryCatalog:
    c = MemoryCatalog()
    c.upsert_repo(profile_with_checks())
    c.upsert_repo(other_profile())
    c.upsert_units(pool_units())
    return c


def test_write_onboarding_reports() -> None:
    storage = MemoryStorage()
    keys = write_onboarding_reports(_catalog(), storage)
    assert keys == [
        f"repos/{MINILIB_REPO_ID}/reports/onboarding.json",
        f"repos/{MINILIB_REPO_ID}/reports/onboarding.md",
        f"repos/{OTHER_REPO_ID}/reports/onboarding.json",
        f"repos/{OTHER_REPO_ID}/reports/onboarding.md",
        "reports/onboarding_summary.json",
        "reports/onboarding_summary.md",
    ]
    data = json.loads(storage.read_bytes(keys[0]))
    assert data["repo_id"] == MINILIB_REPO_ID
    only = write_onboarding_reports(_catalog(), MemoryStorage(), [MINILIB_REPO_ID])
    assert len(only) == 2  # no summary for a single repo


def test_write_asset_reports() -> None:
    storage = MemoryStorage()
    keys = write_asset_reports(_catalog(), storage)
    assert f"assets/{MINILIB_REPO_ID}/bugfix/reports/assets.md" in keys
    assert f"assets/{OTHER_REPO_ID}/bugfix/reports/assets.json" in keys
    assert keys[-2:] == ["reports/workspace.json", "reports/workspace.md"]
    assert keys == sorted(keys[:-2]) + keys[-2:]


def test_write_report_files(tmp_path: Path) -> None:
    report = onboarding_report(profile_with_checks())
    paths = write_report_files(tmp_path / "out", "onb", report)
    assert [p.name for p in paths] == ["onb.json", "onb.md"]
    assert paths[1].read_text() == report.to_markdown()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["onb.json", "onb.md"]
