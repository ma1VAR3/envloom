"""Tests for HarborSandbox: command construction with a fake Docker CLI, plus a docker run."""

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from envloom.errors import SandboxError, SandboxInfraError
from envloom.sandbox import (
    EnvironmentSpec,
    ExecRequest,
    ImageRef,
    SandboxBackend,
    SandboxSession,
    SandboxSpec,
    check_network_isolation,
)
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


def test_context_digest_tracks_symlinks_not_modes(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    (root / "s.sh").write_text("echo\n")
    before = context_digest(root)
    (root / "s.sh").chmod(0o755)
    assert context_digest(root) == before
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
    with pytest.raises(SandboxInfraError, match="timed out") as info:
        HarborSandbox(cli=cli).build(_spec(tmp_path))
    assert info.value.kind == "provider_error"
    down = CLIResult(1, "", "ERROR: error during connect: Get http://x/_ping: EOF")
    cli = FakeCLI({"image inspect": CLIResult(1, "", ""), "build ": down})
    with pytest.raises(SandboxInfraError) as info:
        HarborSandbox(cli=cli).build(_spec(tmp_path))
    assert info.value.kind == "provider_error"


def test_only_local_docker_is_supported() -> None:
    with pytest.raises(SandboxError, match="local Docker"):
        HarborSandbox(env="modal")


def _spec_box(**kw: object) -> SandboxSpec:
    data: dict[str, object] = {
        "image": ImageRef(tag="envloom-0123456789ab"),
        "env": {"B": "2", "A": "1"},
    }
    data.update(kw)
    return SandboxSpec.model_validate(data)


def _request(tmp_path: Path, **kw: object) -> ExecRequest:
    data: dict[str, object] = {
        "image": ImageRef(tag="envloom-0123456789ab"),
        "command": ["python", "-c", "print(1)"],
        "workdir": tmp_path,
        "env": {"K": "V"},
    }
    data.update(kw)
    return ExecRequest.model_validate(data)


def test_run_args_isolate_the_container() -> None:
    sb = HarborSandbox(cli=FakeCLI())
    args = sb.run_args(_spec_box(cpus=3, memory_mb=1024, max_lifetime_s=60), "c1")
    assert args[:3] == ["run", "--detach", "--rm"]
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--pull") + 1] == "never"
    assert args[args.index("--cpus") + 1] == "3"
    assert args[args.index("--memory") + 1] == "1024m"
    assert "--pids-limit" in args
    assert args.index("A=1") < args.index("B=2")  # sorted env
    assert args[-2:] == ["envloom-0123456789ab", "60"] and args[-4:-2] == ["--entrypoint", "sleep"]
    assert "-v" not in args and "--volume" not in args and "--mount" not in args
    net = sb.run_args(_spec_box(network=True), "c2")
    assert net[net.index("--network") + 1] == "bridge"


def test_start_failure_raises_infra_error() -> None:
    cli = FakeCLI({"run --detach": CLIResult(125, "", "no such image")})
    with pytest.raises(SandboxInfraError) as info:
        HarborSandbox(cli=cli).start(_spec_box())
    assert info.value.kind == "sandbox_start" and cli.calls[-1][0] == "rm"


def test_session_exec_put_get_stop(tmp_path: Path) -> None:
    cli = FakeCLI({"exec --workdir": CLIResult(3, "out", "err")})
    box = HarborSandbox(cli=cli).start(_spec_box())
    assert isinstance(box, SandboxSession) and box.id.startswith("envloom-")
    res = box.exec(["python", "x.py"], cwd="/work", env={"Z": "1"}, timeout_s=5)
    assert (res.exit_code, res.stdout, res.infra_error) == (3, "out", None)
    call = cli.calls[-1]
    assert call[:3] == ["exec", "--workdir", "/work"] and "Z=1" in call
    assert call[-2:] == ["python", "x.py"] and "sh" in call
    (tmp_path / "d").mkdir()
    box.put(tmp_path / "d", "/work")
    assert cli.calls[-2] == ["exec", box.id, "mkdir", "-p", "/work"]
    assert cli.calls[-1] == ["cp", f"{tmp_path / 'd'}/.", f"{box.id}:/work"]
    (tmp_path / "f.txt").write_text("x")
    box.put(tmp_path / "f.txt", "/a/b/f.txt")
    assert cli.calls[-2][-1] == "/a/b" and cli.calls[-1][-1] == f"{box.id}:/a/b/f.txt"
    assert box.get("/work/missing", tmp_path / "m") is False  # fake cp produced nothing
    box.stop()
    box.stop()
    assert [c[0] for c in cli.calls].count("rm") == 1
    assert box.exec(["true"]).infra_error == "sandbox_lost"


def test_session_get_missing_and_lost() -> None:
    cli = FakeCLI({"exec envloom": CLIResult(1, "", "")})
    box = HarborSandbox(cli=cli).start(_spec_box())
    assert box.get("/work/nope", Path("unused")) is False
    cli.rules = {"exec envloom": CLIResult(1, "", "Error: No such container: x")}
    with pytest.raises(SandboxInfraError) as info:
        box.get("/work/x", Path("unused"))
    assert info.value.kind == "sandbox_lost"
    with pytest.raises(SandboxInfraError):
        box.put(Path("/nonexistent-dir-envloom"), "/work")


def test_session_exec_timeout_kills_process() -> None:
    cli = FakeCLI({"exec envloom": CLIResult(None, "", "", timed_out=True)})
    box = HarborSandbox(cli=cli).start(_spec_box())
    res = box.exec(["sleep", "99"], timeout_s=1)
    assert res.timed_out and res.exit_code is None
    assert "kill -9" in cli.calls[-1][-1]


def test_session_exec_classifies_infra() -> None:
    cli = FakeCLI(
        {
            "exec envloom": CLIResult(137, "", ""),
            "inspect --format": CLIResult(0, "true false", ""),
        }
    )
    box = HarborSandbox(cli=cli).start(_spec_box())
    assert box.exec(["x"]).infra_error == "resource_exhausted"
    cli.rules = {"exec envloom": CLIResult(1, "", "Error response: container is not running")}
    assert box.exec(["x"]).infra_error == "sandbox_lost"
    cli.rules = {"exec envloom": CLIResult(137, "", ""), "inspect --format": CLIResult(1, "", "")}
    assert box.exec(["x"]).infra_error == "resource_exhausted"
    cli.rules = {
        "exec envloom": CLIResult(137, "", ""),
        "inspect --format": CLIResult(0, "false true", ""),
    }
    assert box.exec(["x"]).infra_error is None


def test_one_shot_exec_uses_a_session(tmp_path: Path) -> None:
    cli = FakeCLI()
    req = _request(tmp_path, collect=["r.xml", "/etc/passwd", "../x"], out_dir=tmp_path / "o")
    res = HarborSandbox(cli=cli).exec(req)
    assert res.exit_code == 0 and res.infra_error is None
    verbs = [c[0] for c in cli.calls]
    assert verbs[0] == "run" and verbs[-1] == "rm"
    copies = [c for c in cli.calls if c[0] == "cp"]
    assert copies[0][-1].endswith(":/work")
    assert len(copies) == 2 and copies[1][1].endswith(":/work/r.xml")  # unsafe paths skipped
    failing = FakeCLI({"run --detach": CLIResult(1, "", "daemon down")})
    res = HarborSandbox(cli=failing).exec(req)
    assert res.infra_error == "sandbox_start" and "daemon down" in res.infra_detail


def test_pull(tmp_path: Path) -> None:
    present = FakeCLI({"image inspect": CLIResult(0, "sha256:id", "")})
    ref = HarborSandbox(cli=present).pull("reg.example/x@sha256:" + "a" * 64)
    assert ref.digest == "sha256:" + "a" * 64 and ref.registry_ref == ref.tag
    assert all(c[0] != "pull" for c in present.calls)
    missing = FakeCLI(
        {"image inspect": CLIResult(1, "", ""), "pull --quiet": CLIResult(1, "", "denied")}
    )
    with pytest.raises(SandboxInfraError) as info:
        HarborSandbox(cli=missing).pull("reg.example/x:1")
    assert info.value.kind == "image_pull"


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
        EnvironmentSpec(dockerfile="FROM python:3.12-slim\nWORKDIR /work\n", context_dir=ctx)
    )
    assert (
        sb.build(
            EnvironmentSpec(dockerfile="FROM python:3.12-slim\nWORKDIR /work\n", context_dir=ctx)
        ).tag
        == image.tag
    )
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
        ExecRequest(
            image=image,
            command=["python", "-c", script],
            workdir=work,
            collect=["out"],
            out_dir=tmp_path / "o",
            timeout_s=120,
        )
    )
    assert res.exit_code == 0, res.stderr
    assert "NONET" in res.stdout
    assert (tmp_path / "o" / "out" / "r.txt").read_text() == "hello!"
    assert not (work / "out").exists()
    slow = sb.exec(ExecRequest(image=image, command=["sleep", "30"], workdir=work, timeout_s=2))
    assert slow.timed_out


@pytest.mark.docker
def test_docker_session_and_network_isolation(tmp_path: Path) -> None:
    if not _docker_ok():
        pytest.skip("docker daemon not available")
    sb = HarborSandbox()
    image = sb.build(
        EnvironmentSpec(dockerfile="FROM python:3.12-slim\nWORKDIR /work\n", context_dir=tmp_path)
    )
    gate = check_network_isolation(sb, image)
    assert gate.passed, gate.details_ref
    with sb.start(SandboxSpec(image=image, env={"GREETING": "hi"}, max_lifetime_s=120)) as box:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.txt").write_text("A\n")
        box.put(tmp_path / "src", "/app/data")
        res = box.exec(
            ["sh", "-c", "cat data/a.txt; echo $GREETING $X"], cwd="/app", env={"X": "y"}
        )
        assert res.stdout.split() == ["A", "hi", "y"]
        slow = box.exec(["sleep", "30"], timeout_s=2)
        assert slow.timed_out
        assert box.exec(["true"]).exit_code == 0  # still usable after a timeout
        assert box.get("/app/data", tmp_path / "back")
        assert (tmp_path / "back" / "a.txt").read_text() == "A\n"
        assert not box.get("/nope", tmp_path / "x")
    assert box.exec(["true"]).infra_error == "sandbox_lost"
