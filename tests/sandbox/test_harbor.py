"""Tests for HarborSandbox: command construction with a fake Docker CLI, plus a docker run."""

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from envloom.errors import SandboxError
from envloom.sandbox import EnvironmentSpec, ExecRequest, ImageRef, SandboxBackend
from envloom.sandbox.harbor import (
    CLIResult,
    HarborSandbox,
    SubprocessDockerCLI,
    context_digest,
    image_tag,
)


class FakeCLI:
    """Records calls and answers from a script of (prefix, result) rules."""

    def __init__(self, rules: dict[str, CLIResult] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.rules = rules or {}

    def __call__(
        self, args: Sequence[str], *, timeout: float, stdin: str | None = None
    ) -> CLIResult:
        self.calls.append(list(args))
        key = " ".join(args[:2])
        for prefix, result in self.rules.items():
            if key.startswith(prefix):
                return result
        return CLIResult(0, "", "")


def _spec(tmp_path: Path, text: str = "FROM python:3.12-slim") -> EnvironmentSpec:
    ctx = tmp_path / "ctx"
    ctx.mkdir(exist_ok=True)
    (ctx / "a.py").write_text("x = 1\n")
    return EnvironmentSpec(dockerfile=text, context_dir=ctx)


def test_image_tag_is_content_addressed(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    tag = image_tag(spec)
    assert tag.startswith("envloom-") and len(tag) == len("envloom-") + 12
    (spec.context_dir / "__pycache__").mkdir()
    (spec.context_dir / "__pycache__" / "a.pyc").write_bytes(b"junk")
    assert image_tag(spec) == tag  # volatile files are ignored
    (spec.context_dir / "a.py").write_text("x = 2\n")
    assert image_tag(spec) != tag
    assert image_tag(spec.model_copy(update={"dockerfile": "FROM x"})) != image_tag(spec)


def test_context_digest_tracks_symlinks_and_modes(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    (root / "s.sh").write_text("echo\n")
    before = context_digest(root)
    (root / "s.sh").chmod(0o755)
    assert context_digest(root) != before
    (root / "link").symlink_to("s.sh")
    assert context_digest(root) != before


def test_build_reuses_existing_image(tmp_path: Path) -> None:
    cli = FakeCLI({"image inspect": CLIResult(0, "sha256:abc\n", "")})
    sb = HarborSandbox(cli=cli)
    assert isinstance(sb, SandboxBackend)
    ref = sb.build(_spec(tmp_path))
    assert ref.digest == "sha256:abc"
    assert all(c[0] != "build" for c in cli.calls)


def test_build_runs_docker_build(tmp_path: Path) -> None:
    state = {"built": False}

    class CLI(FakeCLI):
        def __call__(
            self, args: Sequence[str], *, timeout: float, stdin: str | None = None
        ) -> CLIResult:
            self.calls.append(list(args))
            if args[0] == "image":
                return CLIResult(0, "sha256:new", "") if state["built"] else CLIResult(1, "", "")
            if args[0] == "build":
                assert Path(args[args.index("--file") + 1]).read_text() == "FROM y"
                state["built"] = True
            return CLIResult(0, "", "")

    cli = CLI()
    spec = _spec(tmp_path, "FROM y").model_copy(update={"network_at_build": False})
    ref = HarborSandbox(cli=cli).build(spec)
    build = next(c for c in cli.calls if c[0] == "build")
    assert build[build.index("--tag") + 1] == ref.tag
    assert "--network" in build and build[-1] == str(spec.context_dir)
    assert ref.digest == "sha256:new"


def test_build_failure_raises(tmp_path: Path) -> None:
    cli = FakeCLI({"image inspect": CLIResult(1, "", ""), "build ": CLIResult(1, "", "boom")})
    with pytest.raises(SandboxError, match="boom"):
        HarborSandbox(cli=cli).build(_spec(tmp_path))
    cli = FakeCLI({"image inspect": CLIResult(1, "", ""), "build ": CLIResult(None, "", "", True)})
    with pytest.raises(SandboxError, match="timed out"):
        HarborSandbox(cli=cli).build(_spec(tmp_path))


def test_only_local_docker_is_supported() -> None:
    with pytest.raises(SandboxError, match="local Docker"):
        HarborSandbox(env="modal")


def _request(tmp_path: Path, **kw: object) -> ExecRequest:
    data: dict[str, object] = {
        "image": ImageRef(tag="envloom-0123456789ab"),
        "command": ["python", "-c", "print(1)"],
        "workdir": tmp_path,
        "env": {"B": "2", "A": "1"},
    }
    data.update(kw)
    return ExecRequest.model_validate(data)


def test_create_args_isolate_the_container(tmp_path: Path) -> None:
    sb = HarborSandbox(cli=FakeCLI())
    args = sb.create_args(_request(tmp_path, cpus=3, memory_mb=1024), "c1")
    assert args[:3] == ["create", "--name", "c1"]
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--cpus") + 1] == "3"
    assert args[args.index("--memory") + 1] == "1024m"
    assert "--pids-limit" in args
    assert args.index("A=1") < args.index("B=2")  # sorted env
    assert args[-4:] == ["envloom-0123456789ab", "python", "-c", "print(1)"]
    assert "-v" not in args and "--volume" not in args and "--mount" not in args
    net = sb.create_args(_request(tmp_path, network=True), "c2")
    assert net[net.index("--network") + 1] == "bridge"


def test_exec_copies_in_runs_collects_and_cleans_up(tmp_path: Path) -> None:
    cli = FakeCLI(
        {
            "start --attach": CLIResult(3, "out", "err"),
            "inspect --format": CLIResult(0, "3 false\n", ""),
        }
    )
    req = _request(tmp_path, collect=["r.xml", "/etc/passwd", "../x"], out_dir=tmp_path / "o")
    res = HarborSandbox(cli=cli).exec(req)
    assert (res.exit_code, res.stdout, res.timed_out, res.infra_error) == (3, "out", False, None)
    verbs = [c[0] for c in cli.calls]
    assert verbs[:3] == ["create", "cp", "start"] and verbs[-1] == "rm"
    copy_in = cli.calls[1]
    assert copy_in[1] == f"{tmp_path}/." and copy_in[2].endswith(":/work")
    copies_out = [c for c in cli.calls if c[0] == "cp"][1:]
    assert len(copies_out) == 1 and copies_out[0][1].endswith(":/work/r.xml")


def test_exec_timeout_kills(tmp_path: Path) -> None:
    cli = FakeCLI({"start --attach": CLIResult(None, "", "", timed_out=True)})
    res = HarborSandbox(cli=cli).exec(_request(tmp_path))
    assert res.timed_out and res.exit_code is None
    assert [c[0] for c in cli.calls if c[0] == "kill"] == ["kill"]
    assert cli.calls[-1][0] == "rm"


def test_exec_classifies_infra_errors(tmp_path: Path) -> None:
    cli = FakeCLI({"create --name": CLIResult(1, "", "no such image")})
    res = HarborSandbox(cli=cli).exec(_request(tmp_path))
    assert res.infra_error == "create_failed" and cli.calls[-1][0] == "rm"
    cli = FakeCLI({"cp ": CLIResult(1, "", "disk")})
    assert HarborSandbox(cli=cli).exec(_request(tmp_path)).infra_error == "copy_in_failed"
    cli = FakeCLI({"inspect --format": CLIResult(0, "137 true", "")})
    assert HarborSandbox(cli=cli).exec(_request(tmp_path)).infra_error == "oom_killed"
    cli = FakeCLI(
        {
            "start --attach": CLIResult(125, "", "Error response from daemon: x"),
            "inspect --format": CLIResult(1, "", ""),
        }
    )
    res = HarborSandbox(cli=cli).exec(_request(tmp_path))
    assert res.exit_code == 125 and res.infra_error == "docker_error"


def test_subprocess_cli_missing_binary() -> None:
    with pytest.raises(SandboxError, match="not found"):
        SubprocessDockerCLI("definitely-not-docker-xyz")(["info"], timeout=5)


def test_subprocess_cli_runs_and_times_out(tmp_path: Path) -> None:
    fake = tmp_path / "fakedocker"
    fake.write_text('#!/bin/sh\nif [ "$1" = slow ]; then sleep 5; fi\necho "$@"\n')
    fake.chmod(0o755)
    cli = SubprocessDockerCLI(str(fake))
    assert cli(["ps", "-a"], timeout=10).stdout.strip() == "ps -a"
    assert cli(["slow"], timeout=0.2).timed_out


def _docker_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=False)
    return proc.returncode == 0


@pytest.mark.docker
def test_docker_build_exec_collect(tmp_path: Path) -> None:
    if not _docker_ok():
        pytest.skip("docker daemon not available")
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    sb = HarborSandbox()
    image = sb.build(
        EnvironmentSpec(
            dockerfile="FROM python:3.12-slim\nWORKDIR /work\n", context_dir=ctx
        )
    )
    assert sb.build(EnvironmentSpec(dockerfile="FROM python:3.12-slim\nWORKDIR /work\n",
                                    context_dir=ctx)).tag == image.tag
    work = tmp_path / "w"
    work.mkdir()
    (work / "in.txt").write_text("hello")
    script = (
        "import pathlib, urllib.request\n"
        "pathlib.Path('out').mkdir()\n"
        "pathlib.Path('out/r.txt').write_text(pathlib.Path('in.txt').read_text() + '!')\n"
        "try:\n    urllib.request.urlopen('http://example.com', timeout=3); print('NET')\n"
        "except Exception: print('NONET')\n"
    )
    res = sb.exec(
        ExecRequest(image=image, command=["python", "-c", script], workdir=work,
                    collect=["out"], out_dir=tmp_path / "o", timeout_s=120)
    )
    assert res.exit_code == 0, res.stderr
    assert "NONET" in res.stdout
    assert (tmp_path / "o" / "out" / "r.txt").read_text() == "hello!"
    assert not (work / "out").exists()
    slow = sb.exec(ExecRequest(image=image, command=["sleep", "30"], workdir=work, timeout_s=2))
    assert slow.timed_out
