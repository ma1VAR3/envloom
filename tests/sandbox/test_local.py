"""Tests for the unsafe local sandbox used by Docker-free tests."""

from pathlib import Path

import pytest

from envloom.errors import SandboxInfraError
from envloom.sandbox import (
    EnvironmentSpec,
    ExecRequest,
    ExecResult,
    ImageRef,
    SandboxBackend,
    SandboxSession,
    SandboxSpec,
    check_network_isolation,
    run_request,
)
from envloom.sandbox.local import UnsafeLocalSandbox


def test_runs_fixture_suite_and_collects_output(minilib_copy: Path, tmp_path: Path) -> None:
    sandbox = UnsafeLocalSandbox()
    assert isinstance(sandbox, SandboxBackend)
    image = sandbox.build(EnvironmentSpec(dockerfile="FROM python:3.12", context_dir=minilib_copy))
    out = tmp_path / "out"
    result = sandbox.exec(
        ExecRequest(
            image=image,
            command=["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=r.xml"],
            workdir=minilib_copy,
            collect=["r.xml"],
            out_dir=out,
        )
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert (out / "r.xml").exists()
    assert not (minilib_copy / "r.xml").exists()  # the workdir itself is never modified


def test_timeout_is_reported(tmp_path: Path) -> None:
    sandbox = UnsafeLocalSandbox()
    image = sandbox.build(EnvironmentSpec(dockerfile="x", context_dir=tmp_path))
    result = sandbox.exec(
        ExecRequest(
            image=image,
            command=["python", "-c", "import time; time.sleep(5)"],
            workdir=tmp_path,
            timeout_s=0.2,
        )
    )
    assert result.timed_out
    assert result.exit_code is None


def test_local_session_lifecycle(tmp_path: Path) -> None:
    sandbox = UnsafeLocalSandbox()
    image = sandbox.pull("reg.example/x@sha256:" + "b" * 64)
    assert image.registry_ref and image.digest == "sha256:" + "b" * 64
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.txt").write_text("A")
    with sandbox.start(SandboxSpec(image=image, env={"G": "g"})) as box:
        assert isinstance(box, SandboxSession) and box.id.startswith("local-")
        box.put(tmp_path / "d", "/app")
        box.put(tmp_path / "d" / "a.txt", "/other/b.txt")
        res = box.exec(
            [
                "python",
                "-c",
                "import os; print(open('a.txt').read(), os.environ['G'], os.environ['X'])",
            ],
            cwd="/app",
            env={"X": "x"},
        )
        assert res.stdout.split() == ["A", "g", "x"]
        assert box.get("/other/b.txt", tmp_path / "out" / "b.txt")
        assert box.get("/app", tmp_path / "outdir") and (tmp_path / "outdir" / "a.txt").exists()
        assert not box.get("/nope", tmp_path / "n")
        bad = box.exec(["true"], cwd="/../escape")
        assert bad.infra_error == "other"
    assert box.exec(["true"]).infra_error == "sandbox_lost"
    box.stop()


class _FakeSession:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout

    @property
    def id(self) -> str:
        return "fake"

    def exec(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 600.0,
    ) -> ExecResult:
        return ExecResult(exit_code=0, stdout=self.stdout, stderr="", duration_s=0.0)

    def put(self, local_path: Path, remote_path: str) -> None:
        raise SandboxInfraError("sandbox_lost", "gone")

    def get(self, remote_path: str, local_path: Path) -> bool:
        return False

    def stop(self) -> None:
        pass

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


class _FakeBackend(UnsafeLocalSandbox):
    name = "fake"

    def __init__(self, stdout: str | None) -> None:
        self.stdout = stdout

    def start(self, spec: SandboxSpec) -> _FakeSession:  # type: ignore[override]
        if self.stdout is None:
            raise SandboxInfraError("sandbox_start", "no capacity")
        return _FakeSession(self.stdout)


def test_check_network_isolation_verdicts() -> None:
    image = ImageRef(tag="x")
    assert check_network_isolation(_FakeBackend("ISOLATED\n"), image).passed
    leaky = check_network_isolation(_FakeBackend("REACHED 1.1.1.1:53"), image)
    assert not leaky.passed and "REACHED" in (leaky.details_ref or "")
    down = check_network_isolation(_FakeBackend(None), image)
    assert not down.passed and "no capacity" in (down.details_ref or "")


def test_run_request_reports_put_failures(tmp_path: Path) -> None:
    req = ExecRequest(image=ImageRef(tag="x"), command=["true"], workdir=tmp_path)
    res = run_request(_FakeBackend("ok"), req)
    assert res.infra_error == "sandbox_lost" and res.exit_code is None
    res = run_request(_FakeBackend(None), req)
    assert res.infra_error == "sandbox_start"


@pytest.mark.network
def test_unsafe_local_fails_network_isolation() -> None:
    gate = check_network_isolation(UnsafeLocalSandbox(), ImageRef(tag="host"))
    assert not gate.passed
