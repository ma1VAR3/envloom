"""Tests for the unsafe local sandbox used by Docker-free tests."""

from pathlib import Path

from envloom.sandbox import EnvironmentSpec, ExecRequest, SandboxBackend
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
