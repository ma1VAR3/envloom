"""In-memory fakes of the Phase 1 contracts, shared by tests of every stream.

They implement the Protocols in ``envloom.storage``, ``envloom.catalog`` and the family contexts
with the smallest correct behavior, so packages can be tested before (and independently of) the
real implementations. They are test helpers, not part of the package.
"""

import hashlib
import logging
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from envloom.errors import NotFoundError, StorageKeyError
from envloom.llm.base import LLMClient
from envloom.runner.base import Runner
from envloom.sandbox.base import EnvironmentSpec, ImageRef, SandboxBackend
from envloom.sandbox.local import UnsafeLocalSandbox
from envloom.schemas.assets import ONBOARDING_ARTIFACTS, ArtifactName
from envloom.schemas.repo import RepoProfile, RepoStatus
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.task import Task
from envloom.schemas.unit import Unit, UnitStatus
from envloom.seeding import make_rng

FIXTURES = Path(__file__).parent / "fixtures"
MINILIB_REPO_ID = "r-minilib-00000000"


class MemoryStorage:
    """Dict-backed :class:`~envloom.storage.Storage`."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._cache = Path(tempfile.mkdtemp(prefix="envloom-memstore-"))

    @property
    def url(self) -> str:
        """Pseudo URL."""
        return "memory://"

    def read_bytes(self, key: str) -> bytes:
        """Return the object at ``key``."""
        try:
            return self._data[key]
        except KeyError:
            raise StorageKeyError(key) from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Store ``data``."""
        self._data[key] = bytes(data)

    def exists(self, key: str) -> bool:
        """Whether ``key`` exists."""
        return key in self._data

    def delete(self, key: str) -> None:
        """Delete ``key`` if present."""
        self._data.pop(key, None)

    def list_keys(self, prefix: str) -> Iterator[str]:
        """Keys under ``prefix``, sorted."""
        yield from sorted(k for k in self._data if k.startswith(prefix))

    def put_blob(self, data: bytes) -> str:
        """Content-addressed put."""
        digest = hashlib.sha256(data).hexdigest()
        self._data.setdefault(f"blobs/{digest}", bytes(data))
        return digest

    def get_blob(self, sha256: str) -> bytes:
        """Blob by digest."""
        return self.read_bytes(f"blobs/{sha256}")

    def upload_dir(self, local_dir: Path, prefix: str) -> list[str]:
        """Copy a local tree under ``prefix``."""
        keys = []
        for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            key = f"{prefix.rstrip('/')}/{path.relative_to(local_dir).as_posix()}"
            self._data[key] = path.read_bytes()
            keys.append(key)
        return keys

    def materialize(self, prefix: str) -> Path:
        """Write ``prefix`` to a fresh local directory."""
        root = Path(tempfile.mkdtemp(dir=self._cache))
        base = prefix.rstrip("/") + "/"
        for key, data in sorted(self._data.items()):
            if key.startswith(base):
                dst = root / key[len(base) :]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
        return root


class MemoryCatalog:
    """Dict-backed :class:`~envloom.catalog.Catalog`."""

    def __init__(self) -> None:
        self.repos: dict[str, RepoProfile] = {}
        self.units: dict[str, Unit] = {}
        self.tasks: dict[str, Task] = {}
        self.rollouts: dict[str, RolloutResult] = {}

    def migrate(self) -> None:
        """No-op."""

    def upsert_repo(self, profile: RepoProfile) -> None:
        """Store a profile."""
        self.repos[profile.repo_id] = profile

    def get_repo(self, repo_id: str) -> RepoProfile:
        """Profile by ID."""
        if repo_id not in self.repos:
            raise NotFoundError(repo_id)
        return self.repos[repo_id]

    def list_repos(self, *, status: RepoStatus | None = None) -> list[RepoProfile]:
        """Profiles, optionally by status."""
        return [r for _, r in sorted(self.repos.items()) if status is None or r.status == status]

    def set_repo_status(
        self, repo_id: str, status: RepoStatus, *, holdout: bool | None = None
    ) -> None:
        """Update status/holdout."""
        repo = self.get_repo(repo_id)
        update: dict[str, object] = {"status": status}
        if holdout is not None:
            update["holdout"] = holdout
        self.repos[repo_id] = repo.model_copy(update=update)

    def upsert_units(self, units: Sequence[Unit]) -> None:
        """Store units."""
        for u in units:
            self.units[u.unit_id] = u

    def get_units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Units by ID, in order."""
        missing = [u for u in unit_ids if u not in self.units]
        if missing:
            raise NotFoundError(", ".join(missing))
        return [self.units[u] for u in unit_ids]

    def list_units(
        self,
        *,
        repo_id: str | None = None,
        family: str | None = None,
        status: UnitStatus | None = None,
    ) -> list[Unit]:
        """Units matching all filters."""
        return [
            u
            for _, u in sorted(self.units.items())
            if (repo_id is None or u.repo_id == repo_id)
            and (family is None or u.family == family)
            and (status is None or u.status == status)
        ]

    def upsert_task(self, task: Task) -> None:
        """Store a task."""
        self.tasks[task.task_id] = task

    def get_task(self, task_id: str) -> Task:
        """Task by ID."""
        if task_id not in self.tasks:
            raise NotFoundError(task_id)
        return self.tasks[task_id]

    def find_task(self, variant_id: str) -> Task | None:
        """Task for a variant."""
        return next((t for t in self.tasks.values() if t.variant_id == variant_id), None)

    def add_rollouts(self, results: Sequence[RolloutResult]) -> None:
        """Append rollouts."""
        for r in results:
            self.rollouts.setdefault(r.rollout_id, r)

    def list_rollouts(
        self, *, task_id: str | None = None, policy_version: str | None = None
    ) -> list[RolloutResult]:
        """Rollouts matching all filters."""
        return [
            r
            for r in self.rollouts.values()
            if (task_id is None or r.task_id == task_id)
            and (policy_version is None or r.policy_version == policy_version)
        ]


class FixtureContext:
    """Implements ``BuildContext``, ``MaterializeContext`` and ``GateContext`` over fixture repos.

    Repositories are registered with :meth:`add_repo` from a source directory plus a directory of
    precomputed onboarding indices (``tests/fixtures/indices/<name>``). Code runs in
    :class:`UnsafeLocalSandbox` unless another backend is passed.
    """

    def __init__(
        self,
        scratch: Path,
        *,
        seed: int = 1337,
        family: str = "test",
        family_config: Mapping[str, JsonValue] | None = None,
        sandbox: SandboxBackend | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.storage = MemoryStorage()
        self.catalog = MemoryCatalog()
        self._scratch = scratch
        self._seed = seed
        self._family = family
        self._family_config: Mapping[str, JsonValue] = dict(family_config or {})
        self._sandbox: SandboxBackend = sandbox or UnsafeLocalSandbox()
        self._llm = llm
        self._dirs: dict[str, Path] = {}
        self.logger = logging.getLogger("envloom.tests")
        self.runner: Runner | None = None

    # --- setup ---
    def add_repo(self, profile: RepoProfile, source_dir: Path, indices_dir: Path) -> None:
        """Register a repository and upload its onboarding artifacts."""
        self.catalog.upsert_repo(profile)
        self._dirs[profile.repo_id] = source_dir
        names = {Path(v).name: k for k, v in ONBOARDING_ARTIFACTS.items()}
        for path in sorted(indices_dir.iterdir()):
            if path.name in names:
                key = ONBOARDING_ARTIFACTS[names[path.name]]
                self.storage.write_bytes(f"repos/{profile.repo_id}/{key}", path.read_bytes())

    # --- _ContextBase ---
    @property
    def family_config(self) -> Mapping[str, JsonValue]:
        """Raw family config."""
        return self._family_config

    @property
    def scratch_dir(self) -> Path:
        """Scratch directory."""
        self._scratch.mkdir(parents=True, exist_ok=True)
        return self._scratch

    @property
    def sandbox(self) -> SandboxBackend:
        """Sandbox backend."""
        return self._sandbox

    def rng(self, *scope: str) -> np.random.Generator:
        """Derived RNG."""
        return make_rng(self._seed, self._family, *scope)

    def repo(self, repo_id: str) -> RepoProfile:
        """Profile."""
        return self.catalog.get_repo(repo_id)

    def repo_dir(self, repo_id: str) -> Path:
        """Source directory (treat as read-only)."""
        return self._dirs[repo_id]

    def repo_image(self, repo_id: str) -> ImageRef:
        """Image built from a trivial spec."""
        return self._sandbox.build(
            EnvironmentSpec(dockerfile=f"# {repo_id}", context_dir=self._dirs[repo_id])
        )

    def repo_asset(self, repo_id: str, name: ArtifactName) -> Path:
        """Local copy of an artifact."""
        key = f"repos/{repo_id}/{ONBOARDING_ARTIFACTS[name]}"
        data = self.storage.read_bytes(key)
        dst = self.scratch_dir / "_assets" / repo_id / Path(key).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return dst

    # --- BuildContext ---
    @property
    def llm(self) -> LLMClient | None:
        """LLM client (None by default)."""
        return self._llm

    def existing_units(self, repo_id: str) -> list[Unit]:
        """Units already saved for this family."""
        return self.catalog.list_units(repo_id=repo_id, family=self._family)

    def save_units(self, units: Sequence[Unit]) -> None:
        """Persist units."""
        self.catalog.upsert_units(units)

    # --- Materialize/GateContext ---
    def units(self, unit_ids: Sequence[str]) -> list[Unit]:
        """Units by ID."""
        return self.catalog.get_units(unit_ids)


def minilib_profile(**update: object) -> RepoProfile:
    """A plausible, schema-valid profile of the ``minilib`` fixture (values match its indices)."""
    profile = RepoProfile.model_validate(
        {
            "repo_id": MINILIB_REPO_ID,
            "name": "minilib",
            "source": {
                "url": "file://tests/fixtures/repos/minilib",
                "ref": "fixture",
                "archive_sha256": "0" * 64,
                "retrieved_at": "2026-11-30T00:00:00Z",
            },
            "license": {"spdx": "MIT", "files": ["LICENSE"], "permissive": True},
            "python": {"version": "3.12", "requires": ["pytest"]},
            "fork": {"namespace": "minilib", "rename_map": {}},
            "env": {"base_image_digest": "sha256:" + "0" * 64, "dockerfile_sha256": "0" * 64},
            "tests": {
                "total": 41,
                "collected_ids_file": "indices/tests_all.txt",
                "runtime_s": 0.1,
                "clean_pass_rate": 1.0,
            },
            "split": {
                "visible_file": "indices/tests_visible.txt",
                "hidden_file": "indices/tests_hidden.txt",
                "seed": 1337,
                "ratio": 0.5,
            },
            "coverage": {
                "db": "indices/coverage_map.json",
                "line_rate": 1.0,
                "per_test_contexts": True,
            },
            "docs": {
                "index_file": "indices/docs_index.jsonl",
                "passages": 18,
                "sources": ["docstrings", "markdown", "readme"],
                "api_doc_coverage": 1.0,
            },
            "functions": {"index_file": "indices/function_index.json", "count": 11, "public": 11},
            "size": {"loc": 120, "files": 4, "modules": 4},
            "feasibility": {"score": 1.0, "checks": [], "recommendation": "accept"},
            "status": "accepted",
            "tool_version": "0.0.0",
        }
    )
    return profile.model_copy(update=update) if update else profile


def minilib_context(scratch: Path, **kwargs: object) -> FixtureContext:
    """A :class:`FixtureContext` with ``minilib`` registered (accepted, public)."""
    ctx = FixtureContext(scratch, **kwargs)  # type: ignore[arg-type]  # forwarded keyword args
    ctx.add_repo(
        minilib_profile(), FIXTURES / "repos" / "minilib", FIXTURES / "indices" / "minilib"
    )
    return ctx


def copy_tree(src: Path, dst: Path) -> Path:
    """Copy a fixture tree to a writable location."""
    shutil.copytree(src, dst)
    return dst
