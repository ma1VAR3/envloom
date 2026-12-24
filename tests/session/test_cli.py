"""The session CLI: thin wrappers over Workspace.session (docs/08 §2)."""

import json

from typer.testing import CliRunner

from envloom.cli import app
from tests.session.conftest import SYNC, WsFactory, student_for, train_steps


def _json(output: str) -> dict[str, object]:
    data = json.loads(output)
    assert isinstance(data, dict)
    return data


def test_session_cli_round_trip(make_ws: WsFactory) -> None:
    ws = make_ws()
    location = ws.location
    cli = CliRunner()
    out = cli.invoke(
        app, ["session", "start", "--name", "run", "--policy-version", "sim-v0", "-w", location]
    )
    assert out.exit_code == 0, out.output
    status = _json(out.stdout)
    assert status["name"] == "run" and status["state"] == "active"
    with ws.session("run", config=None) as sess:  # a trainer works on it in between
        train_steps(sess, ws, student_for(ws), 1, batch=2, timeout=30)
    out = cli.invoke(app, ["session", "pause", "--name", "run", "--reason", "eval", "-w", location])
    assert out.exit_code == 0, out.output
    assert _json(out.stdout)["state"] == "paused"
    out = cli.invoke(app, ["session", "status", "--name", "run", "-w", location])
    status = _json(out.stdout)
    assert status["state"] == "paused" and status["state_reason"] == "eval"
    counts = status["counts"]
    assert isinstance(counts, dict) and counts["proposals"] == 1
    out = cli.invoke(app, ["session", "resume", "--name", "run", "-w", location])
    assert _json(out.stdout)["state"] == "active"
    out = cli.invoke(app, ["session", "stop", "--name", "run", "-w", location])
    assert _json(out.stdout)["state"] == "stopped"
    out = cli.invoke(app, ["session", "list", "-w", location])
    assert json.loads(out.stdout.splitlines()[0])["name"] == "run"
    for args in (["session", "replay", "--name", "run"], ["replay", "--session", "run"]):
        out = cli.invoke(app, [*args, "-w", location])
        assert out.exit_code == 0, out.output
        assert _json(out.stdout)["proposals"] == 1
    out = cli.invoke(app, ["session", "status", "--name", "nope", "-w", location])
    assert out.exit_code == 2 and "nope" in out.output


def test_session_start_takes_a_config_file(make_ws: WsFactory, tmp_path: object) -> None:
    from pathlib import Path

    import yaml

    ws = make_ws()
    cfg = Path(str(tmp_path)) / "session.yaml"
    cfg.write_text(yaml.safe_dump(SYNC))
    out = CliRunner().invoke(
        app,
        [
            "session",
            "start",
            "--name",
            "s2",
            "--policy-version",
            "v0",
            "--config",
            str(cfg),
            "--seed",
            "4",
            "-w",
            ws.location,
        ],
    )
    assert out.exit_code == 0, out.output
    assert ws.session_status("s2").policy_version == "v0"
