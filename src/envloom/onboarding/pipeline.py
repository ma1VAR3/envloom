"""The onboarding pipeline: repository reference → :class:`RepoProfile` (``docs/03``).

Step order [DEFAULT]: fetch → license → rename (fork) → environment → suite runs on the fork
(one coverage run + reruns for flakiness) → upstream baseline (when renamed) → coverage map →
function index → docs index → split → feasibility → artifacts, report and catalog upsert.
Renaming runs *before* the environment build so every index describes the fork that tasks ship;
the upstream baseline run then checks that renaming changed no test outcome.

Every expensive step is cached in ``Storage`` under ``repos/<repo_id>/steps/<step>.json``, keyed by
the hash of its inputs, so re-running resumes and a repeated run with the same inputs and seed
returns the same profile and byte-identical artifacts (``docs/09`` §6). Repository code runs only
in the sandbox; everything in this process is static analysis.
"""

import json
import logging
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from envloom import __version__
from envloom.catalog.base import Catalog
from envloom.config.models import EnvloomConfig
from envloom.errors import (
    ConfigError,
    EnvloomError,
    NotFoundError,
    SandboxError,
    SandboxInfraError,
)
from envloom.ids import canonical_json, make_repo_id, sha256_hex
from envloom.llm.base import LLMClient
from envloom.onboarding import envbuild
from envloom.onboarding.asset_version import ONBOARDING_VERSION, repo_asset_version
from envloom.onboarding.coverage_map import build_coverage_map, line_rate
from envloom.onboarding.curated import get_curated
from envloom.onboarding.docs_index import api_doc_coverage, build_docs_index
from envloom.onboarding.feasibility import FeasibilityInputs, score_feasibility
from envloom.onboarding.functions import build_function_index, measure_size
from envloom.onboarding.layout import ProjectLayout, discover_layout
from envloom.onboarding.license import detect_license
from envloom.onboarding.llm_helper import propose_requirements
from envloom.onboarding.rename import plan_rename, rename_text, rename_tree
from envloom.onboarding.report import render_markdown
from envloom.onboarding.sources import FetchedSource, RepoRef, fetch, parse_ref, tree_sha256
from envloom.onboarding.split import split_tests
from envloom.onboarding.testrun import RunSetup, SuiteRun, analyze_runs, run_suite
from envloom.onboarding.visible import TestGroups, build_visible_tree, group_tests
from envloom.sandbox.base import EnvironmentSpec, ExecRequest, ImageRef, SandboxBackend
from envloom.schemas.assets import ONBOARDING_ARTIFACTS, CoverageMap
from envloom.schemas.repo import (
    CoverageInfo,
    DocsInfo,
    EnvInfo,
    ForkInfo,
    FunctionIndexInfo,
    PythonEnv,
    RepoProfile,
    SourceRef,
    TestInventory,
    TestSplit,
)
from envloom.seeding import make_rng
from envloom.storage.base import Storage

__all__ = ["ONBOARDING_VERSION", "REPO_IMAGE_DIR", "OnboardingError", "onboard_repo"]

#: Storage directory (under ``repos/<repo_id>/``) of the repo base image: ``Dockerfile`` and
#: ``context/`` (the visible fork tree).
REPO_IMAGE_DIR = "base"
#: Install-generated files of the repo base image, under ``REPO_IMAGE_DIR`` (see
#: ``_generated_files``); not part of the repo asset version (a function of the image tag).
GENERATED_FILE = Path(ONBOARDING_ARTIFACTS["base_generated"]).name


Visibility = Literal["public", "private"]
_T = TypeVar("_T")

#: Per-test timeout inside suite runs [DEFAULT].
PER_TEST_TIMEOUT_S = 120.0


class OnboardingError(EnvloomError):
    """Onboarding a repository failed at a step (the message names the step)."""


@dataclass(slots=True)
class _Env:
    image: ImageRef | None
    candidate: envbuild.EnvCandidate | None
    dockerfile: str
    error: str


@dataclass(slots=True)
class _RepoImage:
    image: ImageRef | None
    dockerfile: str
    error: str
    pruned_files: list[str]
    source_only_in_app: bool | None = None
    """Whether the package imports only from ``/app`` (``None``: not checkable on this backend)."""
    location_detail: str = ""


#: Probe run in the repo base image: where do the library's import names resolve, and is there any
#: copy of them in site-packages? The overlay must replace the *only* copy of the source.
_LOCATION_PROBE = """
import importlib, json, pathlib, site, sys
names = sys.argv[1:]
files = {}
for name in names:
    try:
        mod = importlib.import_module(name)
        files[name] = getattr(mod, "__file__", None) or ",".join(getattr(mod, "__path__", []))
    except Exception as exc:
        files[name] = "ERROR " + repr(exc)
dirs = set(site.getsitepackages()) | {site.getusersitepackages()}
copies = sorted(
    str(p) for d in dirs for n in names
    for p in (pathlib.Path(d) / n, pathlib.Path(d) / (n + ".py")) if p.exists()
)
print(json.dumps({"files": files, "site_copies": copies}, sort_keys=True))
"""


#: Probe run in the repo base image: SHA-256 of every regular file under ``/app`` (caches skipped),
#: or, with paths as arguments, those files' bytes (base64). The image build (editable install)
#: can write files such as ``_version.py`` that the stored fork lacks (``base/generated.json``).
_APP_PROBE = """
import base64, hashlib, json, os, sys
root = "/app"
if sys.argv[1:]:
    out = {}
    for rel in sys.argv[1:]:
        with open(os.path.join(root, rel), "rb") as fh:
            out[rel] = base64.b64encode(fh.read()).decode()
else:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            path = os.path.join(dirpath, name)
            if name.endswith((".pyc", ".pyo")) or os.path.islink(path):
                continue
            with open(path, "rb") as fh:
                out[os.path.relpath(path, root)] = hashlib.sha256(fh.read()).hexdigest()
print(json.dumps(out, sort_keys=True))
"""

#: Limits on ``base/generated.json``: install-generated files are small (version files, metadata).
_GENERATED_MAX_FILES = 200
_GENERATED_MAX_BYTES = 1_000_000


class _Steps:
    """Input-keyed step cache in Storage (``repos/<id>/steps/<name>.json``)."""

    def __init__(self, storage: Storage, repo_id: str) -> None:
        self.storage = storage
        self.prefix = f"repos/{repo_id}/steps"

    def get(self, name: str, key: str) -> Any:
        path = f"{self.prefix}/{name}.json"
        if not self.storage.exists(path):
            return None
        data = json.loads(self.storage.read_bytes(path))
        return data["output"] if data.get("key") == key else None

    def put(self, name: str, key: str, output: Any) -> None:
        body = {"key": key, "output": output}
        self.storage.write_bytes(f"{self.prefix}/{name}.json", canonical_json(body))


def _key(**inputs: object) -> str:
    return sha256_hex(canonical_json({"v": ONBOARDING_VERSION, **inputs}))


def _resolve(ref: str | RepoRef, visibility: Visibility | None) -> tuple[RepoRef, Visibility]:
    parsed = parse_ref(ref) if isinstance(ref, str) else ref
    if parsed.kind == "curated":
        parsed = get_curated(parsed.location).to_ref()
        return parsed, visibility or "public"
    if parsed.kind == "pypi":
        return parsed, visibility or "public"
    if visibility is None:
        raise ConfigError(
            f"state the visibility of {parsed.display} (public or private); it changes renaming "
            "and license defaults (docs/17 §3)"
        )
    return parsed, visibility


def onboard_repo(
    ref: str | RepoRef,
    *,
    storage: Storage,
    catalog: Catalog,
    sandbox: SandboxBackend,
    config: EnvloomConfig,
    visibility: Visibility | None = None,
    logger: logging.Logger | None = None,
    llm: LLMClient | None = None,
    work_dir: Path | None = None,
) -> RepoProfile:
    """Onboard one repository and return its profile (also stored and upserted in the catalog).

    Args:
        ref: Repository reference (``docs/03`` §1) or a parsed :class:`RepoRef`.
        storage: Workspace storage; artifacts go under ``repos/<repo_id>/``.
        catalog: Receives the profile.
        sandbox: Runs the repository's code (never this process).
        config: Effective configuration (``onboarding``, ``seed``, ``llm``).
        visibility: ``public`` or ``private``; required except for curated and PyPI refs.
        logger: Logger for progress messages.
        llm: Optional client for the Tier-1 environment helper (``onboarding.llm_env_helper``).
        work_dir: Scratch directory (a temporary directory by default).

    Raises:
        ConfigError: If visibility is missing for a ref that requires it.
        OnboardingError: If a step fails irrecoverably (fetching, renaming).
    """
    log = logger or logging.getLogger(__name__)
    parsed, vis = _resolve(ref, visibility)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="envloom-onboard-", dir=work_dir) as tmp:
        return _Pipeline(parsed, vis, storage, catalog, sandbox, config, log, llm, Path(tmp)).run()


class _Pipeline:
    def __init__(
        self,
        ref: RepoRef,
        visibility: Visibility,
        storage: Storage,
        catalog: Catalog,
        sandbox: SandboxBackend,
        config: EnvloomConfig,
        log: logging.Logger,
        llm: LLMClient | None,
        work: Path,
    ) -> None:
        self.ref = ref
        self.visibility = visibility
        self.storage = storage
        self.catalog = catalog
        self.sandbox = sandbox
        self.config = config
        self.cfg = config.onboarding
        self.log = log
        self.llm = llm
        self.work = work
        self.timings: dict[str, float] = {}

    def _timed(self, name: str, fn: Callable[[], _T]) -> _T:
        start = time.monotonic()
        try:
            return fn()
        finally:
            self.timings[name] = round(self.timings.get(name, 0.0) + time.monotonic() - start, 3)

    # ------------------------------------------------------------------ main
    def run(self) -> RepoProfile:
        self.log.info("onboarding %s", self.ref.display)
        try:
            src = self._timed("fetch", lambda: fetch(self.ref, self.work / "source"))
        except EnvloomError as exc:
            raise OnboardingError(f"fetch of {self.ref.display} failed: {exc}") from exc
        repo_id = make_repo_id(src.name, src.url, src.ref, src.archive_sha256)
        steps = _Steps(self.storage, repo_id)
        self.log.info("%s: pinned %s (%s)", repo_id, src.ref, src.archive_sha256[:12])
        prefix = f"repos/{repo_id}"
        if steps.get("source", src.archive_sha256) is None:
            self._timed("upload", lambda: self.storage.upload_dir(src.root, f"{prefix}/source"))
            steps.put("source", src.archive_sha256, True)

        license_info = detect_license(src.root)
        src_layout = discover_layout(src.root)
        renamed = self.cfg.rename.enabled and self.visibility == "public"
        rename_map = plan_rename(src_layout, self.cfg.rename.namespace_prefix) if renamed else {}
        fork = self.work / "fork"
        try:
            result = self._timed(
                "rename", lambda: rename_tree(src.root, fork, src_layout, rename_map)
            )
        except (OSError, ValueError) as exc:
            raise OnboardingError(f"{repo_id}: renaming failed: {exc}") from exc
        fork_sha = tree_sha256(fork)
        if steps.get("fork", fork_sha) is None:
            self.storage.upload_dir(fork, f"{prefix}/fork")
            steps.put("fork", fork_sha, True)
        layout = discover_layout(fork)

        env = self._timed("env_build", lambda: self._build_env(steps, fork, fork_sha, layout, src))
        setup = self._setup(layout, src)
        runs_out = self._timed(
            "test_runs", lambda: self._fork_runs(steps, repo_id, env, fork, fork_sha, setup)
        )
        baseline: list[str] | None = None
        if renamed and env.image is not None and runs_out["inventory"]["passing"]:
            baseline = self._timed(
                "baseline", lambda: self._baseline(steps, env, src, src_layout, setup)
            )
        return self._finish(
            repo_id,
            src,
            license_info,
            layout,
            result.namespace,
            result.rename_map,
            env,
            setup,
            runs_out,
            baseline,
            rename_map,
            fork,
        )

    # ------------------------------------------------------------ environment
    def _setup(self, layout: ProjectLayout, src: FetchedSource) -> RunSetup:
        install: Literal["editable", "pythonpath"] = (
            "pythonpath" if self.sandbox.name == "unsafe_local" else "editable"
        )
        return RunSetup(
            install=install,
            import_root=layout.import_root,
            source_pkgs=tuple(layout.import_names),
            per_test_timeout_s=PER_TEST_TIMEOUT_S,
            env=(("SETUPTOOLS_SCM_PRETEND_VERSION", src.version_hint or "0.0.0"),),
        )

    def _build_env(
        self,
        steps: _Steps,
        fork: Path,
        fork_sha: str,
        layout: ProjectLayout,
        src: FetchedSource,
    ) -> _Env:
        candidates = envbuild.env_candidates(layout, pretend_version=src.version_hint)
        key = _key(fork=fork_sha, candidates=[envbuild.render_dockerfile(c) for c in candidates])
        cached = steps.get("env", key)
        if cached is not None:
            candidates.sort(key=lambda c: c.label != cached.get("label"))
        errors: list[str] = []
        for cand in candidates:
            env = self._try_build(cand, fork)
            if env.image is not None:
                steps.put("env", key, {"label": cand.label})
                return env
            errors.append(f"[{cand.label}] {env.error}")
        error = "\n".join(errors)
        if self.llm is not None and self.cfg.llm_env_helper.enabled and candidates:
            extra = self._llm_requirements(layout, error, src)
            if extra:
                cand = replace(candidates[-1], label="llm", extra_requirements=tuple(extra))
                env = self._try_build(cand, fork)
                if env.image is not None:
                    return env
                error += f"\n[llm] {env.error}"
        return _Env(None, None, "", error)

    def _try_build(self, cand: envbuild.EnvCandidate, fork: Path) -> _Env:
        dockerfile = envbuild.render_dockerfile(cand)
        spec = EnvironmentSpec(dockerfile=dockerfile, context_dir=fork, python_version=cand.python)
        try:
            image = self.sandbox.build(spec)
        except SandboxError as exc:
            _raise_if_infra(exc)
            self.log.warning("environment candidate %s failed", cand.label)
            return _Env(None, cand, dockerfile, str(exc)[-3000:])
        return _Env(image, cand, dockerfile, "")

    def _llm_requirements(self, layout: ProjectLayout, error: str, src: FetchedSource) -> list[str]:
        assert self.llm is not None
        defaults = self.config.llm.defaults
        try:
            return propose_requirements(
                self.llm,
                provider=defaults.provider,
                model=defaults.model,
                layout=layout,
                failure_log=error,
                seed_path=f"onboard/{src.archive_sha256[:16]}/env",
            )
        except (EnvloomError, PermissionError) as exc:
            self.log.warning("LLM environment helper unavailable: %s", exc)
            return []

    # ------------------------------------------------------------- test runs
    def _suite_timeout(self, coverage: bool) -> float:
        base = self.cfg.thresholds.max_suite_runtime_s * 2 + 600
        return base * 2 if coverage else base

    def _fork_runs(
        self,
        steps: _Steps,
        repo_id: str,
        env: _Env,
        fork: Path,
        fork_sha: str,
        setup: RunSetup,
    ) -> dict[str, Any]:
        n_runs = self.cfg.flaky_reruns
        key = _key(
            image=env.image.tag if env.image else None,
            fork=fork_sha,
            runs=n_runs,
            setup=[
                setup.install,
                setup.import_root,
                list(setup.source_pkgs),
                setup.per_test_timeout_s,
                [list(e) for e in setup.env],
            ],
            seed=self.config.seed,
        )
        cached = steps.get("runs", key)
        if cached is not None:
            self.timings.update(cached.get("timings", {}))
            return dict(cached)
        out: dict[str, Any] = {
            "inventory": {
                "collected": [],
                "passing": [],
                "flaky": [],
                "failing": [],
                "skipped": [],
                "runtime_s": 0.0,
                "durations": {},
            },
            "coverage_files": {},
            "line_rate": 0.0,
            "collection_errors": [],
            "no_addopts": False,
            "installed": False,
            "requires": [],
            "runs_ok": False,
            "log_tail": env.error[-3000:],
        }
        if env.image is None:
            return out
        image = env.image
        first = run_suite(
            self.sandbox, image, fork, setup, coverage=True, timeout_s=self._suite_timeout(True)
        )
        runs: list[SuiteRun] = [first]
        modules = sorted({t.split("::", 1)[0] for t in first.collected})
        for i in range(1, n_runs):
            order = list(modules)
            if order:
                perm = make_rng(self.config.seed, "onboard", repo_id, "rerun", str(i)).permutation(
                    len(order)
                )
                order = [modules[int(j)] for j in perm]
            runs.append(
                run_suite(
                    self.sandbox,
                    image,
                    fork,
                    setup,
                    paths=order,
                    timeout_s=self._suite_timeout(False),
                    no_addopts=first.no_addopts,
                )
            )
        inv = analyze_runs(runs)
        cov_files: dict[str, Any] = {}
        rate = 0.0
        if first.coverage_json is not None:
            cmap = build_coverage_map(repo_id, first.coverage_json, set(inv.passing))
            cov_files = {"tests": cmap.tests, "files": cmap.files}
            rate = line_rate(first.coverage_json)
        out.update(
            inventory={
                "collected": inv.collected,
                "passing": inv.passing,
                "flaky": inv.flaky,
                "failing": inv.failing,
                "skipped": inv.skipped,
                "runtime_s": round(inv.runtime_s, 3),
                "durations": {k: round(v, 4) for k, v in sorted(inv.durations.items())},
            },
            coverage_files=cov_files,
            line_rate=round(rate, 6),
            collection_errors=sorted({e for r in runs for e in r.collection_errors}),
            no_addopts=first.no_addopts,
            installed=first.installed,
            requires=self._freeze(image),
            runs_ok=any(r.ok for r in runs),
            log_tail=first.log_tail,
            timings={"test_runs": round(sum(r.wall_s for r in runs), 3)},
        )
        steps.put("runs", key, out)
        return out

    def _freeze(self, image: ImageRef) -> list[str]:
        with tempfile.TemporaryDirectory(prefix="envloom-freeze-") as tmp:
            res = self.sandbox.exec(
                ExecRequest(
                    image=image,
                    command=[
                        "python",
                        "-m",
                        "pip",
                        "freeze",
                        "--all",
                        "--disable-pip-version-check",
                    ],
                    workdir=Path(tmp),
                    timeout_s=300,
                )
            )
        if res.exit_code != 0:
            return []
        lines = [ln.strip() for ln in res.stdout.splitlines()]
        return sorted({ln for ln in lines if ln and not ln.startswith(("#", "-e "))})

    def _baseline(
        self,
        steps: _Steps,
        env: _Env,
        src: FetchedSource,
        src_layout: ProjectLayout,
        setup: RunSetup,
    ) -> list[str]:
        assert env.image is not None
        key = _key(image=env.image.tag, source=src.archive_sha256, setup=setup.install)
        cached = steps.get("baseline", key)
        if cached is not None:
            return list(cached)
        src_setup = RunSetup(
            install=setup.install,
            import_root=src_layout.import_root,
            source_pkgs=tuple(src_layout.import_names),
            per_test_timeout_s=setup.per_test_timeout_s,
            env=setup.env,
        )
        run = run_suite(
            self.sandbox, env.image, src.root, src_setup, timeout_s=self._suite_timeout(False)
        )
        passing = sorted(t for t, o in run.outcomes.items() if o == "passed")
        steps.put("baseline", key, passing)
        return passing

    # ------------------------------------------------------------- artifacts
    def _finish(
        self,
        repo_id: str,
        src: FetchedSource,
        license_info: Any,
        layout: ProjectLayout,
        namespace: str,
        full_rename_map: dict[str, str],
        env: _Env,
        setup: RunSetup,
        runs: Mapping[str, Any],
        baseline: list[str] | None,
        rename_map: dict[str, str],
        fork: Path,
    ) -> RepoProfile:
        inv = runs["inventory"]
        passing: list[str] = list(inv["passing"])
        broken: list[str] = []
        if baseline is not None:
            mapped = {rename_text(t, rename_map) for t in baseline}
            ok = set(passing) | set(inv["flaky"])
            broken = sorted(mapped - ok)
        usable = sorted(set(passing) - set(broken))
        groups = group_tests(fork, usable)
        visible, hidden = split_tests(
            usable,
            seed=self.config.seed,
            repo_id=repo_id,
            ratio=self.cfg.split.visible_ratio,
            stratify_by=self.cfg.split.stratify_by,
            groups=groups.group_of,
            forced_visible=set(groups.group_of.values()) - groups.prunable,
        )
        repo_image = self._timed(
            "repo_image",
            lambda: self._repo_image(repo_id, env, fork, layout, groups, hidden),
        )
        functions = self._timed(
            "function_index", lambda: build_function_index(repo_id, fork, layout)
        )
        passages = self._timed("docs_index", lambda: build_docs_index(fork, layout))
        doc_cov = api_doc_coverage(functions.functions, passages)
        size = measure_size(fork, layout)
        cov_files = runs["coverage_files"]
        keep = set(usable)
        cmap = CoverageMap(repo_id=repo_id, tests=[], files={})
        if cov_files:
            old_tests: list[str] = cov_files["tests"]
            new_tests = [t for t in old_tests if t in keep]
            remap = {old_tests.index(t): i for i, t in enumerate(new_tests)}
            files: dict[str, dict[str, list[int]]] = {}
            for path, lines in cov_files["files"].items():
                kept = {ln: [remap[i] for i in idx if i in remap] for ln, idx in lines.items()}
                kept = {ln: idx for ln, idx in kept.items() if idx}
                if kept:
                    files[path] = kept
            cmap = CoverageMap(repo_id=repo_id, tests=new_tests, files=files)

        durations: dict[str, float] = inv["durations"]
        runtime = float(inv["runtime_s"])
        overhead = max(0.0, runtime - sum(durations.get(t, 0.0) for t in inv["collected"]))
        hidden_runtime = sum(durations.get(t, 0.0) for t in hidden) + overhead
        failing_effective = [t for t in inv["failing"] if t not in set(broken)]
        denom = len(usable) + len(failing_effective)
        pass_rate = len(usable) / denom if denom else 0.0
        collected = inv["collected"]
        flaky_fraction = len(inv["flaky"]) / len(collected) if collected else 0.0
        installs = env.image is not None and bool(runs["runs_ok"])
        feasibility = score_feasibility(
            FeasibilityInputs(
                license=license_info,
                visibility=self.visibility,
                installs_offline=installs,
                clean_pass_rate=pass_rate,
                flaky_fraction=flaky_fraction,
                suite_runtime_s=runtime,
                hidden_runtime_s=hidden_runtime,
                test_count=len(usable),
                line_coverage=float(runs["line_rate"]),
                api_doc_coverage=doc_cov,
                loc=size.loc,
                renamed=bool(rename_map),
                rename_broken=len(broken),
                repo_image_ok=(
                    repo_image.image is not None and repo_image.source_only_in_app is not False
                ),
                repo_image_note=repo_image.location_detail or repo_image.error[-200:],
            ),
            self.cfg.thresholds,
        )
        prefix = f"repos/{repo_id}"
        art = ONBOARDING_ARTIFACTS

        def text_lines(items: list[str]) -> bytes:
            return "".join(f"{t}\n" for t in items).encode()

        st = self.storage
        contents: dict[str, bytes] = {
            "tests_all": text_lines(usable),
            "tests_visible": text_lines(visible),
            "tests_hidden": text_lines(hidden),
            "function_index": _json(functions.model_dump(mode="json")),
            "coverage_map": _json(cmap.model_dump(mode="json")),
            "docs_index": b"".join(
                canonical_json(p.model_dump(mode="json")) + b"\n" for p in passages
            ),
        }
        for name, data in contents.items():
            st.write_bytes(f"{prefix}/{art[name]}", data)
        artifact_sha256 = {name: sha256_hex(data) for name, data in sorted(contents.items())}
        cand = env.candidate
        env_setup = {
            "image_tag": env.image.tag if env.image else None,
            "candidate": cand.label if cand else None,
            "install": setup.install,
            "import_root": setup.import_root,
            "source_pkgs": list(setup.source_pkgs),
            "per_test_timeout_s": setup.per_test_timeout_s,
            "env": dict(setup.env),
            "pytest_no_addopts": bool(runs["no_addopts"]),
            "editable_install_ok": bool(runs["installed"]),
        }
        st.write_bytes(f"{prefix}/env/Dockerfile", env.dockerfile.encode())
        st.write_bytes(f"{prefix}/env/lock.txt", text_lines(list(runs["requires"])))
        st.write_bytes(f"{prefix}/env/setup.json", _json(env_setup))

        retrieved_at = self._retrieved_at(repo_id, src.archive_sha256)
        status: Literal["onboarded", "accepted"] = (
            "accepted"
            if self.cfg.auto_accept and feasibility.recommendation == "accept"
            else "onboarded"
        )
        profile = RepoProfile(
            repo_id=repo_id,
            name=src.name,
            source=SourceRef(
                url=src.url,
                ref=src.ref,
                archive_sha256=src.archive_sha256,
                retrieved_at=retrieved_at,
            ),
            license=license_info,
            python=PythonEnv(
                version=cand.python if cand else "unknown", requires=list(runs["requires"])
            ),
            fork=ForkInfo(namespace=namespace, rename_map=full_rename_map),
            env=EnvInfo(
                base_image_digest=envbuild.base_image_digest(cand) if cand else "none",
                dockerfile_sha256=envbuild.dockerfile_sha256(env.dockerfile),
                env_image_tag=env.image.tag if env.image else None,
                repo_image_tag=repo_image.image.tag if repo_image.image else None,
                repo_image_digest=repo_image.image.digest if repo_image.image else None,
                repo_dockerfile_sha256=(
                    envbuild.dockerfile_sha256(repo_image.dockerfile)
                    if repo_image.dockerfile
                    else None
                ),
            ),
            tests=TestInventory(
                total=len(collected),
                collected_ids_file=art["tests_all"],
                runtime_s=runtime,
                flaky=list(inv["flaky"]),
                excluded=sorted({*inv["failing"], *inv["skipped"], *broken}),
                clean_pass_rate=round(pass_rate, 6),
            ),
            split=TestSplit(
                visible_file=art["tests_visible"],
                hidden_file=art["tests_hidden"],
                seed=self.config.seed,
                ratio=self.cfg.split.visible_ratio,
            ),
            coverage=CoverageInfo(
                db=art["coverage_map"],
                line_rate=float(runs["line_rate"]),
                per_test_contexts=bool(cov_files),
            ),
            docs=DocsInfo(
                index_file=art["docs_index"],
                passages=len(passages),
                sources=sorted({p.source for p in passages}),
                api_doc_coverage=round(doc_cov, 6),
            ),
            functions=FunctionIndexInfo(
                index_file=art["function_index"],
                count=len(functions.functions),
                public=sum(1 for f in functions.functions if f.public),
            ),
            size=size,
            feasibility=feasibility,
            visibility=self.visibility,
            status=status,
            timings=dict(sorted(self.timings.items())),
            tool_version=__version__,
            artifact_sha256=artifact_sha256,
        )
        details = {
            "profile": profile.model_dump(mode="json"),
            "repo_asset_version": repo_asset_version(profile),
            "rename_broken": broken,
            "failing": inv["failing"],
            "skipped": inv["skipped"],
            "collection_errors": runs["collection_errors"],
            "env": env_setup,
            "env_error": env.error,
            "log_tail": runs.get("log_tail", ""),
            "counts": {"visible": len(visible), "hidden": len(hidden), "usable": len(usable)},
            "hidden_runtime_s": round(hidden_runtime, 3),
            "repo_image": {
                "tag": repo_image.image.tag if repo_image.image else None,
                "error": repo_image.error,
                "pruned_files": repo_image.pruned_files,
                "source_only_in_app": repo_image.source_only_in_app,
                "location_detail": repo_image.location_detail,
                "forced_visible_groups": len(set(groups.group_of.values()) - groups.prunable),
            },
        }
        st.write_bytes(f"{prefix}/reports/onboarding.json", _json(details))
        st.write_bytes(f"{prefix}/reports/onboarding.md", render_markdown(details).encode())
        st.write_bytes(f"{prefix}/profile.json", _json(profile.model_dump(mode="json")))
        self.catalog.upsert_repo(profile)
        self.log.info(
            "%s: %s (score %.2f, %d usable tests)",
            repo_id,
            feasibility.recommendation,
            feasibility.score,
            len(usable),
        )
        return profile

    def _repo_image(
        self,
        repo_id: str,
        env: _Env,
        fork: Path,
        layout: ProjectLayout,
        groups: TestGroups,
        hidden: list[str],
    ) -> _RepoImage:
        """Build the repo base image: env image + visible fork at ``/app`` (no hidden tests)."""
        prefix = f"repos/{repo_id}/{REPO_IMAGE_DIR}"
        context = self.work / "base_context"
        shipped = build_visible_tree(fork, context, list(groups.group_of), hidden)
        pruned = sorted({t.split("::", 1)[0] for t in hidden})
        leaked = shipped & set(hidden)
        if leaked:  # cannot happen by construction; never ship a hidden test
            raise OnboardingError(
                f"{repo_id}: hidden tests left in the visible tree: {sorted(leaked)[:3]}"
            )
        steps = _Steps(self.storage, repo_id)
        context_sha = tree_sha256(context)
        if steps.get("repo_context", context_sha) is None:
            for key in list(self.storage.list_keys(f"{prefix}/context/")):
                self.storage.delete(key)
            self.storage.upload_dir(context, f"{prefix}/context")
            steps.put("repo_context", context_sha, True)
        self.storage.write_bytes(f"{prefix}/{GENERATED_FILE}", _json({}))
        if env.image is None or env.candidate is None:
            self.storage.delete(f"{prefix}/Dockerfile")
            return _RepoImage(None, "", "no env image", pruned)
        dockerfile = envbuild.render_repo_dockerfile(env.image.tag, layout.import_root)
        self.storage.write_bytes(f"{prefix}/Dockerfile", dockerfile.encode())
        spec = EnvironmentSpec(
            dockerfile=dockerfile, context_dir=context, python_version=env.candidate.python
        )
        try:
            image = self.sandbox.build(spec)
        except SandboxError as exc:
            _raise_if_infra(exc)
            self.log.warning("%s: repo base image build failed", repo_id)
            return _RepoImage(None, dockerfile, str(exc)[-3000:], pruned)
        if self.sandbox.name == "unsafe_local":  # host interpreter: nothing to inspect
            return _RepoImage(image, dockerfile, "", pruned, None, "not checked (unsafe_local)")
        generated = self._generated_files(image, context)
        self.storage.write_bytes(f"{prefix}/{GENERATED_FILE}", _json(generated))
        ok, detail = self._check_source_location(image, layout.import_names)
        if not ok:
            self.log.warning("%s: repo base image exposes source outside /app: %s", repo_id, detail)
        return _RepoImage(image, dockerfile, "", pruned, ok, detail)

    def _generated_files(self, image: ImageRef, context: Path) -> dict[str, str]:
        """Files under the image's ``/app`` that differ from the build context (base64 bytes).

        Emulating ``/app`` from the stored fork (``envloom.materialize.overlay``) must include
        them, or tests such as "``__version__`` matches the installed metadata" fail outside the
        real image. Best effort: a failed probe records nothing.
        """

        def probe(paths: list[str]) -> dict[str, str] | None:
            with tempfile.TemporaryDirectory(prefix="envloom-probe-") as tmp:
                res = self.sandbox.exec(
                    ExecRequest(
                        image=image,
                        command=["python", "-c", _APP_PROBE, *paths],
                        workdir=Path(tmp),
                        timeout_s=300,
                    )
                )
            try:
                data = json.loads(res.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError):
                self.log.warning("/app probe failed: %s", (res.stderr or res.stdout)[-500:])
                return None
            return {str(k): str(v) for k, v in data.items()}

        in_image = probe([])
        if in_image is None:
            return {}
        local = {
            p.relative_to(context).as_posix(): sha256_hex(p.read_bytes())
            for p in context.rglob("*")
            if p.is_file() and not p.is_symlink()
        }
        changed = sorted(rel for rel, sha in in_image.items() if local.get(rel) != sha)
        if len(changed) > _GENERATED_MAX_FILES:
            self.log.warning("image build wrote %d files under /app; keeping none", len(changed))
            return {}
        data = probe(changed) if changed else {}
        if data is None:
            return {}
        size = sum(len(v) * 3 // 4 for v in data.values())
        if size > _GENERATED_MAX_BYTES:
            self.log.warning("image build wrote %d bytes under /app; keeping none", size)
            return {}
        return dict(sorted(data.items()))

    def _check_source_location(self, image: ImageRef, names: list[str]) -> tuple[bool, str]:
        """The library must import from ``/app`` only, with no copy in site-packages."""
        if not names:
            return True, "no import names"
        with tempfile.TemporaryDirectory(prefix="envloom-probe-") as tmp:
            res = self.sandbox.exec(
                ExecRequest(
                    image=image,
                    command=["python", "-c", _LOCATION_PROBE, *names],
                    workdir=Path(tmp),
                    timeout_s=300,
                )
            )
        try:
            data = json.loads(res.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return False, f"probe failed: {(res.stderr or res.stdout)[-500:]}"
        files: dict[str, str] = data["files"]
        outside = {n: f for n, f in files.items() if not f.startswith("/app/")}
        copies: list[str] = data["site_copies"]
        if outside or copies:
            return False, json.dumps({"outside_app": outside, "site_copies": copies})
        return True, json.dumps(files, sort_keys=True)

    def _retrieved_at(self, repo_id: str, archive_sha256: str) -> datetime:
        """Keep the first retrieval time of identical content, so re-runs reproduce the profile."""
        try:
            prior = self.catalog.get_repo(repo_id)
        except NotFoundError:
            prior = None
        if prior is not None and prior.source.archive_sha256 == archive_sha256:
            return prior.source.retrieved_at
        return datetime.now(UTC).replace(microsecond=0)


#: Infra kinds that say nothing about the repository: onboarding stops (retryable) instead of
#: recording a feasibility verdict.
_ABORT_KINDS = frozenset({"provider_error", "sandbox_lost", "network"})


def _raise_if_infra(exc: SandboxError) -> None:
    if isinstance(exc, SandboxInfraError) and exc.kind in _ABORT_KINDS:
        raise OnboardingError(
            f"sandbox infrastructure failure ({exc.kind}); re-run to resume: {exc}"
        ) from exc


def _json(obj: object) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
