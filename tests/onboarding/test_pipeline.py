"""End-to-end tests of the onboarding pipeline on the minilib fixture (docs/03)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from envloom.config.models import EnvloomConfig
from envloom.errors import ConfigError, SandboxError, SandboxInfraError
from envloom.llm.base import LLMRequest, LLMResponse
from envloom.onboarding import (
    OnboardingError,
    ensure_repo_image,
    onboard_repo,
    repo_asset_version,
)
from envloom.sandbox.base import EnvironmentSpec, ExecRequest, ExecResult, ImageRef, SandboxSpec
from envloom.sandbox.local import UnsafeLocalSandbox
from envloom.schemas import CoverageMap, DocPassage, FunctionIndex
from envloom.schemas.assets import ONBOARDING_ARTIFACTS, UNVERSIONED_ARTIFACTS
from tests.fakes import MemoryCatalog, MemoryStorage


def _config(**onboarding: object) -> EnvloomConfig:
    data: dict[str, object] = {"flaky_reruns": 2}
    data.update(onboarding)
    return EnvloomConfig.model_validate({"onboarding": data})


def _onboard(src: Path, storage: MemoryStorage, catalog: MemoryCatalog, **kw: object):  # type: ignore[no-untyped-def]
    kw.setdefault("visibility", "public")
    kw.setdefault("config", _config())
    kw.setdefault("sandbox", UnsafeLocalSandbox())
    return onboard_repo(str(src), storage=storage, catalog=catalog, **kw)  # type: ignore[arg-type]


def test_onboard_minilib_public(minilib_src: Path) -> None:
    storage, catalog = MemoryStorage(), MemoryCatalog()
    profile = _onboard(minilib_src, storage, catalog)
    assert profile.repo_id.startswith("r-minilib-")
    assert catalog.get_repo(profile.repo_id) == profile
    assert profile.fork.namespace == "acme_minilib"
    assert profile.fork.rename_map == {"minilib": "acme_minilib"}
    assert profile.tests.total == 41 and profile.tests.clean_pass_rate == 1.0
    assert profile.tests.flaky == [] and profile.tests.excluded == []
    assert profile.coverage.line_rate == 1.0 and profile.coverage.per_test_contexts
    assert profile.functions.count == 11 and profile.docs.api_doc_coverage == 1.0
    assert profile.license.spdx == "MIT" and profile.status == "onboarded"
    assert profile.feasibility.recommendation == "review"  # tiny fixture: test count and size
    failed = {c.name for c in profile.feasibility.checks if not c.passed}
    assert failed == {"test_count", "size"}

    prefix = f"repos/{profile.repo_id}"

    def read(name: str) -> str:
        return storage.read_bytes(f"{prefix}/{ONBOARDING_ARTIFACTS[name]}").decode()

    all_tests = read("tests_all").splitlines()
    visible, hidden = read("tests_visible").splitlines(), read("tests_hidden").splitlines()
    assert len(all_tests) == 41 and sorted(visible + hidden) == all_tests
    assert visible and hidden  # split by test definition: parametrized cases move together
    fi = FunctionIndex.model_validate_json(read("function_index"))
    assert {f.file for f in fi.functions} == {
        f"src/acme_minilib/{m}.py" for m in ("mathutil", "stack", "textutil")
    }
    cov = CoverageMap.model_validate_json(read("coverage_map"))
    slug = next(f for f in fi.functions if f.qualname == "slugify")
    covering = cov.tests_for_lines(slug.file, range(slug.line_start, slug.line_end + 1))
    assert "tests/test_textutil.py::test_slugify_basic" in covering
    passages = [DocPassage.model_validate_json(x) for x in read("docs_index").splitlines()]
    assert len(passages) == profile.docs.passages
    assert storage.exists(f"{prefix}/fork/src/acme_minilib/stack.py")
    assert storage.exists(f"{prefix}/source/src/minilib/stack.py")
    assert b"from acme_minilib" in storage.read_bytes(f"{prefix}/fork/tests/test_stack.py")
    for key in (
        "env/Dockerfile",
        "env/lock.txt",
        "env/setup.json",
        "profile.json",
        "reports/onboarding.md",
        "reports/onboarding.json",
    ):
        assert storage.exists(f"{prefix}/{key}"), key
    # repo base image: visible tests only, recorded in the profile, rebuildable from storage
    assert profile.env.repo_image_tag and profile.env.env_image_tag
    assert storage.exists(f"{prefix}/base/Dockerfile")
    base_tests = "".join(
        storage.read_bytes(k).decode()
        for k in storage.list_keys(f"{prefix}/base/context/tests/")
        if k.endswith(".py")
    )
    hidden_funcs = {h.split("::")[-1].split("[")[0] for h in hidden}
    assert hidden_funcs and not any(f"def {f}(" in base_tests for f in hidden_funcs)
    assert not any("__pycache__" in k for k in storage.list_keys(f"{prefix}/base/context/"))
    assert (
        ensure_repo_image(storage, UnsafeLocalSandbox(), profile).tag == profile.env.repo_image_tag
    )
    assert set(profile.artifact_sha256) == set(ONBOARDING_ARTIFACTS) - UNVERSIONED_ARTIFACTS
    report = json.loads(storage.read_bytes(f"{prefix}/reports/onboarding.json"))
    assert report["repo_asset_version"] == repo_asset_version(profile)
    check = next(c for c in profile.feasibility.checks if c.name == "repo_image")
    assert check.passed and "unsafe_local" in check.note
    setup = json.loads(storage.read_bytes(f"{prefix}/env/setup.json"))
    assert setup["install"] == "pythonpath" and setup["source_pkgs"] == ["acme_minilib"]
    assert (
        "Feasibility: **review**" in storage.read_bytes(f"{prefix}/reports/onboarding.md").decode()
    )


def test_onboarding_is_idempotent_and_deterministic(minilib_src: Path, tmp_path: Path) -> None:
    storage, catalog = MemoryStorage(), MemoryCatalog()
    first = _onboard(minilib_src, storage, catalog)
    snapshot = {k: storage.read_bytes(k) for k in storage.list_keys("repos/")}
    second = _onboard(minilib_src, storage, catalog)  # resumes entirely from the step cache
    assert second.model_dump(exclude={"timings"}) == first.model_dump(exclude={"timings"})
    after = {k: storage.read_bytes(k) for k in storage.list_keys("repos/")}
    volatile = {
        f"repos/{first.repo_id}/{k}"
        for k in ("profile.json", "reports/onboarding.json", "reports/onboarding.md")
    }
    assert {k: v for k, v in after.items() if k not in volatile} == {
        k: v for k, v in snapshot.items() if k not in volatile
    }
    # a fresh workspace reproduces the same IDs and artifacts
    other = MemoryStorage()
    third = _onboard(minilib_src, other, MemoryCatalog())
    assert third.repo_id == first.repo_id
    for name in ONBOARDING_ARTIFACTS.values():
        key = f"repos/{first.repo_id}/{name}"
        assert other.read_bytes(key) == storage.read_bytes(key), name


def test_private_repo_is_not_renamed(minilib_src: Path) -> None:
    storage, catalog = MemoryStorage(), MemoryCatalog()
    profile = _onboard(
        minilib_src,
        storage,
        catalog,
        visibility="private",
        config=_config(auto_accept=True, thresholds={"min_tests": 10, "loc_range": [10, 1000]}),
    )
    assert profile.visibility == "private" and profile.fork.rename_map == {}
    assert profile.fork.namespace == "minilib"
    assert profile.feasibility.recommendation == "accept" and profile.status == "accepted"
    assert all(c.name != "rename_equivalent" for c in profile.feasibility.checks)
    fi = storage.read_bytes(f"repos/{profile.repo_id}/indices/function_index.json")
    assert b"src/minilib/stack.py" in fi


def test_visibility_required_for_local_refs(minilib_src: Path) -> None:
    with pytest.raises(ConfigError, match="visibility"):
        _onboard(minilib_src, MemoryStorage(), MemoryCatalog(), visibility=None)


def test_fetch_failure_is_reported(tmp_path: Path) -> None:
    with pytest.raises(OnboardingError, match="fetch"):
        onboard_repo(
            f"file://{tmp_path}/no-such-repo.git",
            storage=MemoryStorage(),
            catalog=MemoryCatalog(),
            sandbox=UnsafeLocalSandbox(),
            config=_config(),
            visibility="public",
        )


class _NoBuildSandbox(UnsafeLocalSandbox):
    """Every image build fails unless the Dockerfile mentions an accepted requirement."""

    name = "nobuild"

    def __init__(self, accept: str | None = None) -> None:
        self.accept = accept

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        if self.accept is not None and self.accept in spec.dockerfile:
            return super().build(spec)
        raise SandboxError("pip install failed: no matching distribution")

    def exec(self, request: ExecRequest) -> ExecResult:
        # pretend the editable install is impossible here, like the unsafe sandbox
        if "--install" in request.command:
            cmd = list(request.command)
            cmd[cmd.index("--install") + 1] = "pythonpath"
            request = request.model_copy(update={"command": cmd})
        return super().exec(request)


class _DaemonDownSandbox(UnsafeLocalSandbox):
    name = "down"

    def build(self, spec: EnvironmentSpec) -> ImageRef:
        raise SandboxInfraError("provider_error", "error during connect")


def test_infrastructure_failure_aborts_instead_of_rejecting(minilib_src: Path) -> None:
    catalog = MemoryCatalog()
    with pytest.raises(OnboardingError, match="re-run"):
        _onboard(minilib_src, MemoryStorage(), catalog, sandbox=_DaemonDownSandbox())
    assert catalog.repos == {}


def test_environment_failure_rejects(minilib_src: Path) -> None:
    storage, catalog = MemoryStorage(), MemoryCatalog()
    profile = _onboard(minilib_src, storage, catalog, sandbox=_NoBuildSandbox())
    assert profile.feasibility.recommendation == "reject"
    assert profile.tests.total == 0 and profile.python.version == "unknown"
    report = storage.read_bytes(f"repos/{profile.repo_id}/reports/onboarding.md").decode()
    assert "no matching distribution" in report


class _FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text='["pytest-magic"]', cache_key="k", from_cache=True)


def test_llm_env_helper_rescues_build(minilib_src: Path) -> None:
    llm = _FakeLLM()
    profile = _onboard(
        minilib_src,
        MemoryStorage(),
        MemoryCatalog(),
        sandbox=_NoBuildSandbox(accept="pytest-magic"),
        llm=llm,
    )
    assert llm.calls == 1 and profile.tests.total == 41
    off = _FakeLLM()
    _onboard(
        minilib_src,
        MemoryStorage(),
        MemoryCatalog(),
        sandbox=_NoBuildSandbox(),
        llm=off,
        config=_config(llm_env_helper={"enabled": False}),
    )
    assert off.calls == 0


def test_rename_breakage_is_detected(minilib_copy: Path) -> None:
    # A test that looks the package up by a bare string is (deliberately) not rewritten.
    (minilib_copy / "tests" / "test_lookup.py").write_text(
        "import importlib\n\n\ndef test_lookup():\n"
        "    name = 'mini' + 'lib'\n    importlib.import_module(name)\n"
    )
    storage, catalog = MemoryStorage(), MemoryCatalog()
    profile = _onboard(minilib_copy, storage, catalog)
    assert "tests/test_lookup.py::test_lookup" in profile.tests.excluded
    check = next(c for c in profile.feasibility.checks if c.name == "rename_equivalent")
    assert check.value == 1 and check.passed
    all_tests = storage.read_bytes(f"repos/{profile.repo_id}/indices/tests_all.txt").decode()
    assert "test_lookup" not in all_tests


def _docker_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=False).returncode
        == 0
    )


@pytest.mark.docker
def test_onboard_minilib_with_docker(minilib_src: Path) -> None:
    if not _docker_ok():
        pytest.skip("docker daemon not available")
    from envloom.sandbox.harbor import HarborSandbox

    storage, catalog = MemoryStorage(), MemoryCatalog()
    local = _onboard(minilib_src, MemoryStorage(), MemoryCatalog())
    profile = _onboard(minilib_src, storage, catalog, sandbox=HarborSandbox())
    assert profile.repo_id == local.repo_id
    assert profile.tests.total == 41 and profile.tests.clean_pass_rate == 1.0
    assert profile.coverage.line_rate == 1.0
    assert profile.python.version == "3.12" and any(
        r.startswith("pytest==") for r in profile.python.requires
    )
    setup = json.loads(storage.read_bytes(f"repos/{profile.repo_id}/env/setup.json"))
    assert setup["editable_install_ok"] is True and setup["image_tag"].startswith("envloom-")
    assert profile.env.repo_image_tag and profile.env.repo_image_tag.startswith("envloom-")
    check = next(c for c in profile.feasibility.checks if c.name == "repo_image")
    assert check.passed, check.note
    sandbox = HarborSandbox()
    image = ensure_repo_image(storage, sandbox, profile)
    probe = (
        "import acme_minilib, pathlib; print(acme_minilib.__file__); "
        "print(len(list(pathlib.Path('/app').rglob('*.pyc')))); "
        "print(sorted(p.name for p in pathlib.Path('/app/tests').glob('*.py')))"
    )
    res = sandbox.exec(
        ExecRequest(
            image=image,
            command=["python", "-c", probe],
            workdir=Path(storage.materialize(f"repos/{profile.repo_id}/env")),
        )
    )
    lines = res.stdout.splitlines()
    assert lines[0].startswith("/app/src/acme_minilib/") and lines[1] == "0", res.stderr
    hidden = storage.read_bytes(f"repos/{profile.repo_id}/indices/tests_hidden.txt").decode()
    with sandbox.start(SandboxSpec(image=image)) as box:
        shipped = box.exec(["sh", "-c", "cat /app/tests/*.py"], cwd="/app").stdout
    for node in hidden.split():
        assert f"def {node.split('::')[-1].split('[')[0]}(" not in shipped
    tests_all = storage.read_bytes(f"repos/{profile.repo_id}/indices/tests_all.txt")
    assert len(tests_all.decode().splitlines()) == 41
