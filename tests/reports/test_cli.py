import json
from pathlib import Path

from typer.testing import CliRunner

from envloom.cli import app
from tests.reports.data import other_profile, pool_units, profile_with_checks, tasks

runner = CliRunner()


def _jsonl(path: Path, records: list[str]) -> Path:
    path.write_text("\n".join(records) + "\n")
    return path


def _profiles(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "a.json"
    a.write_text(profile_with_checks().model_dump_json())
    b = tmp_path / "b.json"
    b.write_text(json.dumps([other_profile().model_dump(mode="json")]))
    return a, b


def test_report_onboarding_single_and_multi(tmp_path: Path) -> None:
    a, b = _profiles(tmp_path)
    single = runner.invoke(app, ["report", "onboarding", str(a)])
    assert single.exit_code == 0, single.output
    assert single.stdout.startswith("# Onboarding report: minilib")

    out = tmp_path / "out"
    multi = runner.invoke(
        app, ["report", "onboarding", str(a), str(b), "--out", str(out), "--json"]
    )
    assert multi.exit_code == 0, multi.output
    assert json.loads(multi.stdout)["report_type"] == "onboarding_summary"
    names = sorted(p.name for p in out.iterdir())
    assert "onboarding_summary.md" in names
    assert "onboarding-r-otherlib-11111111.json" in names


def test_report_assets_filters(tmp_path: Path) -> None:
    units = _jsonl(tmp_path / "u.jsonl", [u.model_dump_json() for u in pool_units()])
    res = runner.invoke(app, ["report", "assets", str(units), "--family", "testwrite"])
    assert res.exit_code == 0, res.output
    assert res.stdout.count("# Asset pool:") == 1
    allpools = runner.invoke(app, ["report", "assets", str(units)])
    assert allpools.stdout.count("# Asset pool:") == 3
    none = runner.invoke(app, ["report", "assets", str(units), "--repo", "r-none-00000000"])
    assert none.exit_code == 2
    assert "no units match" in none.stderr


def test_report_workspace_and_tasks(tmp_path: Path) -> None:
    a, b = _profiles(tmp_path)
    units = _jsonl(tmp_path / "u.jsonl", [u.model_dump_json() for u in pool_units()])
    ws = runner.invoke(
        app,
        ["report", "workspace", "--profiles", str(a), "--profiles", str(b), "--units", str(units)],
    )
    assert ws.exit_code == 0, ws.output
    assert "# Workspace summary (2 repositories)" in ws.stdout
    t = _jsonl(tmp_path / "t.jsonl", [x.model_dump_json() for x in tasks()])
    res = runner.invoke(app, ["report", "tasks", str(t), "--label", "demo"])
    assert res.exit_code == 0, res.output
    assert "# Task gate report: demo" in res.stdout


def test_report_bad_input_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    res = runner.invoke(app, ["report", "onboarding", str(bad)])
    assert res.exit_code == 2
    assert "not valid JSON" in res.stderr
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}")
    assert runner.invoke(app, ["report", "tasks", str(wrong)]).exit_code == 2
    assert runner.invoke(app, ["report", "assets", str(tmp_path / "missing.jsonl")]).exit_code == 2
    assert runner.invoke(app, ["report", "workspace", "--units", str(wrong)]).exit_code == 2


def _profile_file(tmp_path: Path) -> Path:
    f = tmp_path / "profile.yaml"
    f.write_text(
        "profile_id: proxy@mini-swe-agent\nagent: mini-swe-agent\nmodel: qwen/qwen3.8-27b\n"
        "provider: openrouter\n"
    )
    return f


def test_cost_estimate_under_and_over(tmp_path: Path) -> None:
    prof = _profile_file(tmp_path)
    base = ["cost", "estimate", "--profile", str(prof), "--tasks", "10", "--rollouts", "4"]
    under = runner.invoke(app, [*base, "--budget", "50"])
    assert under.exit_code == 0, under.output
    assert "UNDER budget" in under.stdout
    over = runner.invoke(app, [*base, "--budget", "0.01", "--json", "--out", str(tmp_path / "o")])
    assert over.exit_code == 1
    data = json.loads(over.stdout)
    assert data["budgets"][0]["status"] == "over"
    assert (tmp_path / "o" / "cost.md").exists()


def test_cost_estimate_units_config_pricing(tmp_path: Path) -> None:
    cfg = tmp_path / "envloom.yaml"
    cfg.write_text("llm: {budget_usd: 0.5}\n")
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "models:\n  anthropic/claude-sonnet-5.5: {input_per_mtok: 0, output_per_mtok: 0}\n"
    )
    assumptions = tmp_path / "a.yaml"
    assumptions.write_text("as_of: '2027-02-02'\n")
    res = runner.invoke(
        app,
        [
            "cost",
            "estimate",
            "--units",
            "100",
            "--config",
            str(cfg),
            "--pricing",
            str(prices),
            "--assumptions",
            str(assumptions),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "naturalize" in res.stdout
    assert "llm.budget_usd" in res.stdout
    assert "2027-02-02" in res.stdout
    bad = runner.invoke(app, ["cost", "estimate", "--profile", str(tmp_path / "nope.yaml")])
    assert bad.exit_code == 2
