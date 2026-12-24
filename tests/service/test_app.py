"""HTTP service round trip with an in-process client (docs/08 §3, Phase 3 exit)."""

import io
import tarfile

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from envloom.schemas.rollout import RolloutResult
from envloom.service.app import create_app, task_tarball
from tests.session.conftest import SYNC, WsFactory, student_for

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_http_round_trip(make_ws: WsFactory) -> None:
    ws = make_ws()
    student = student_for(ws)
    sess = ws.session("run", policy_version="sim-v0", config=SYNC)
    try:
        client = TestClient(create_app(ws, {"run": sess}, token=TOKEN))
        assert client.get("/v1/health").json()["status"] == "ok"
        assert client.post("/v1/sessions/run/propose", json={"n": 2}).status_code == 401
        bad = {"Authorization": "Bearer nope"}
        assert client.get("/v1/sessions/run/status", headers=bad).status_code == 401
        assert client.get("/v1/sessions/other/status", headers=AUTH).status_code == 404
        # propose -> download -> roll out -> report -> advance
        out = client.post("/v1/sessions/run/propose", json={"n": 3}, headers=AUTH)
        assert out.status_code == 200, out.text
        batch = out.json()
        assert batch["status"] == "full" and len(batch["tasks"]) == 3
        first = batch["tasks"][0]
        tar = client.get(first["download_url"], headers=AUTH)
        assert tar.status_code == 200 and tar.headers["content-type"] == "application/gzip"
        with tarfile.open(fileobj=io.BytesIO(tar.content), mode="r:gz") as archive:
            assert "task.toml" in archive.getnames()
        results: list[RolloutResult] = []
        for task in batch["tasks"]:
            record = ws.catalog.get_task(task["task_id"])
            results.extend(student.rollouts(record, task["group_size"]))
        body = [r.model_dump(mode="json") for r in results]
        rep = client.post("/v1/sessions/run/report", json=body, headers=AUTH)
        assert rep.status_code == 200, rep.text
        assert rep.json()["received"] == len(results)
        student.train(results)
        version = student.advance()
        adv = client.post(
            "/v1/sessions/run/advance",
            json={"policy_version": version, "train_steps": 1},
            headers=AUTH,
        )
        assert adv.status_code == 200 and adv.json()["policy_version"] == version
        status = client.get("/v1/sessions/run/status", headers=AUTH).json()
        assert status["counts"]["rollouts"] == len(results)
        pred = client.get(
            "/v1/predict", params={"session": "run", "task_id": first["task_id"]}, headers=AUTH
        )
        assert pred.status_code == 200 and 0 <= pred.json()["p_mean"] <= 1
        # control, holdout and errors
        ctl = client.post(
            "/v1/sessions/run/control", json={"action": "pause", "reason": "eval"}, headers=AUTH
        )
        assert ctl.json()["state"] == "paused"
        paused = client.post("/v1/sessions/run/propose", json={"n": 1}, headers=AUTH).json()
        assert paused["status"] == "paused" and paused["tasks"] == []
        assert client.post("/v1/sessions/run/holdout", headers=AUTH).status_code == 200
        assert client.get("/v1/tasks/t-0000000000000000", headers=AUTH).status_code == 404
        unknown = [results[0].model_copy(update={"task_id": "t-ffffffffffffffff"})]
        rej = client.post(
            "/v1/sessions/run/report",
            json=[r.model_dump(mode="json") for r in unknown],
            headers=AUTH,
        )
        assert rej.status_code == 404
        assert (
            client.post("/v1/sessions/run/report", json=[{"x": 1}], headers=AUTH).status_code == 422
        )
        spec = client.get("/openapi.json").json()
        assert "/v1/sessions/{name}/propose" in spec["paths"]
        assert "RolloutResult" in spec["components"]["schemas"]
    finally:
        sess.close()
    replay = ws.replay_session("run")  # a paused propose proposes nothing
    assert replay.proposals == 1 and replay.state_digest == sess.engine.state_digest()


def test_task_tarball_is_deterministic(make_ws: WsFactory) -> None:
    ws = make_ws()
    spec = ws.sample_specs("synthetic", ws.catalog.list_repos()[0].repo_id, n=1)[0]
    task = ws.materialize(spec)
    path = ws.storage.materialize(task.path)
    assert task_tarball(path) == task_tarball(path)


def test_unauthenticated_app_for_loopback(make_ws: WsFactory) -> None:
    ws = make_ws()
    with ws.session("open", policy_version="v0", config=SYNC) as sess:
        client = TestClient(create_app(ws, {"open": sess}, token=None))
        assert client.get("/v1/sessions/open/status").status_code == 200


def test_serve_refuses_to_start_without_a_token(
    make_ws: WsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from envloom.cli import app

    ws = make_ws()
    monkeypatch.delenv("ENVLOOM_TOKEN", raising=False)
    cli = CliRunner()
    out = cli.invoke(app, ["serve", "--session", "run", "-w", ws.location])
    assert out.exit_code == 2 and "ENVLOOM_TOKEN" in out.output
    out = cli.invoke(
        app, ["serve", "--session", "run", "--no-auth", "--host", "0.0.0.0", "-w", ws.location]
    )
    assert out.exit_code == 2 and "loopback" in out.output
