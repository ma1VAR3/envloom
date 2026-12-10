"""The workspace CLI end to end on minilib (unsafe local sandbox, reconstruct family only)."""

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from envloom.cli import app

MINILIB = Path(__file__).parent / "fixtures" / "repos" / "minilib"


def test_cli_onboard_build_sample_materialize(tmp_path: Path) -> None:
    run = CliRunner().invoke
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "seed": 3,
                "resources": {"local_cache_dir": str(tmp_path / "cache")},
                "backends": {"sandbox": {"kind": "unsafe_local"}},
                "onboarding": {"flaky_reruns": 2},
            }
        )
    )
    ws = str(tmp_path / "ws")
    assert run(app, ["init", ws, "--config", str(cfg)]).exit_code == 0

    missing = run(app, ["onboard", str(MINILIB), "-w", ws])
    assert missing.exit_code == 1 and "visibility" in missing.output  # reported per ref
    res = run(app, ["onboard", str(MINILIB), "--visibility", "public", "-w", ws])
    assert res.exit_code == 0, res.output
    repo_id = json.loads(res.output)["repo_ids"][0]

    listed = run(app, ["repos", "list", "-w", ws]).output
    assert repo_id in listed and "onboarded" in listed
    shown = json.loads(run(app, ["repos", "show", repo_id, "-w", ws]).output)
    assert shown["eligible_families"]["reconstruct"]["eligible"] is True
    assert run(app, ["assets", "build", "--family", "reconstruct", "-w", ws]).exit_code == 2
    assert run(app, ["repos", "accept", repo_id, "-w", ws]).exit_code == 0

    res = run(app, ["assets", "build", "--family", "reconstruct", "-w", ws])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["pools"][0]["units_validated"] > 0

    res = run(
        app, ["tasks", "sample", "--family", "reconstruct", "--repo", repo_id, "-n", "2", "-w", ws]
    )
    assert res.exit_code == 0, res.output
    specs = tmp_path / "specs.jsonl"
    specs.write_text(res.output)
    assert len(res.output.splitlines()) == 2

    res = run(app, ["tasks", "materialize", str(specs), "--no-determinism", "-w", ws])
    assert res.exit_code == 0, res.output
    task_id, status, path, _ = res.output.splitlines()[0].split("\t")
    assert status == "valid" and path == f"tasks/{task_id}"
    assert json.loads(run(app, ["tasks", "show", task_id, "-w", ws]).output)["status"] == "valid"

    report = run(app, ["report", "onboarding", "-w", ws])
    assert report.exit_code == 0 and repo_id in report.output
    assert "reconstruct" in run(app, ["report", "assets", "-w", ws]).output
    assert "curated:attrs" in run(app, ["repos", "curated"]).output
    assert "reconstruct" in run(app, ["families", "list"]).output
