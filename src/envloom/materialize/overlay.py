"""Thin task overlays on a per-repository base image [DEFAULT] (``docs/04`` §3a, ``docs/05`` §3).

Thousands of variants of one repository share one **repo base image**: the environment plus the
clean fork at ``/app`` with visible tests only (hidden tests removed exactly as
:func:`envloom.materialize.layout.ship_visible_tests` does), no ``.git`` and no bytecode. A task
only carries what differs from that base:

``environment/overlay/<path>``
    whole replacement files, relative to the repository root (never diffs: a diff of a planted
    change reveals the fix);
``environment/overlay.json``
    an :class:`OverlayManifest` (sorted, canonical JSON);
``environment/Dockerfile``
    ``FROM <base image>``, copy ``overlay/`` onto ``/app``, apply deletions.

Runtimes that cannot build images start the base image and call the standalone, stdlib-only
:func:`envloom.materialize.verifier_kit.apply_overlay` with the manifest and overlay directory.
"""

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Self

from pydantic import Field, model_validator

from envloom.errors import NotFoundError
from envloom.families.base import BuildContext, GateContext, MaterializeContext
from envloom.materialize.layout import ship_visible_tests
from envloom.materialize.taskfiles import write_file
from envloom.materialize.testrun import copy_repo
from envloom.materialize.verifier_kit import apply_overlay
from envloom.schemas._base import Record, VersionedRecord

__all__ = [
    "OVERLAY_DIR",
    "OVERLAY_MANIFEST",
    "OverlayFile",
    "OverlayManifest",
    "agent_tree",
    "base_image_ref",
    "emulate_base_tree",
    "write_overlay",
]

#: Directory (under ``environment/``) holding replacement files.
OVERLAY_DIR = "overlay"
#: Manifest file name (under ``environment/``).
OVERLAY_MANIFEST = "overlay.json"

AnyContext = BuildContext | MaterializeContext | GateContext


def _check_rel(path: str) -> str:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or not p.parts or path != p.as_posix():
        raise ValueError(f"overlay paths must be normalized relative POSIX paths, got {path!r}")
    return path


class OverlayFile(Record):
    """One replacement file of an overlay."""

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: int = Field(default=0o644, ge=0, le=0o777)

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_rel(self.path)
        return self


class OverlayManifest(VersionedRecord):
    """``environment/overlay.json``: what to change on the repo base image at start."""

    base_image: str
    """Tag or ``tag@digest`` of the repository base image."""
    repo_asset_version: str
    repo_root: str = "/app"
    files: list[OverlayFile] = Field(default_factory=list)
    delete: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Self:
        paths = [f.path for f in self.files]
        if paths != sorted(set(paths)):
            raise ValueError("overlay files must be sorted and unique")
        if self.delete != sorted(set(self.delete)):
            raise ValueError("overlay deletions must be sorted and unique")
        for path in self.delete:
            _check_rel(path)
        if set(paths) & set(self.delete):
            raise ValueError("a path cannot be both replaced and deleted")
        return self

    def canonical_json(self) -> str:
        """Sorted, indented JSON with a trailing newline (deterministic bytes)."""
        return json.dumps(self.model_dump(mode="json"), indent=1, sort_keys=True) + "\n"


def write_overlay(
    env_dir: Path,
    files: Mapping[str, bytes],
    *,
    base_image: str,
    repo_asset_version: str,
    delete: Sequence[str] = (),
    repo_root: str = "/app",
    extra_dockerfile_lines: Sequence[str] = (),
) -> OverlayManifest:
    """Write ``overlay/``, ``overlay.json`` and the ``Dockerfile`` into ``env_dir``."""
    if not files:
        raise ValueError("an overlay needs at least one file")
    manifest = OverlayManifest(
        base_image=base_image,
        repo_asset_version=repo_asset_version,
        repo_root=repo_root,
        files=[
            OverlayFile(path=_check_rel(p), sha256=hashlib.sha256(files[p]).hexdigest())
            for p in sorted(files)
        ],
        delete=sorted(set(delete)),
    )
    for f in manifest.files:
        target = env_dir / OVERLAY_DIR / f.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[f.path])
        target.chmod(f.mode)
    write_file(env_dir / OVERLAY_MANIFEST, manifest.canonical_json())
    lines = [f"FROM {base_image}", *extra_dockerfile_lines, f"COPY {OVERLAY_DIR}/ {repo_root}/"]
    if manifest.delete:
        lines.append("RUN rm -rf " + " ".join(f"{repo_root}/{p}" for p in manifest.delete))
    write_file(env_dir / "Dockerfile", "\n".join(lines) + "\n")
    return manifest


def base_image_ref(ctx: AnyContext, repo_id: str, override: str | None = None) -> str:
    """``tag@digest`` (or tag) of the repo base image, unless ``override`` is given."""
    if override:
        return override
    image = ctx.repo_image(repo_id)
    return image.tag + (f"@{image.digest}" if image.digest else "")


def _lines(path: Path) -> list[str]:
    return sorted(
        {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    )


def emulate_base_tree(ctx: AnyContext, repo_id: str, dst: Path) -> Path:
    """Build the contents of the repo base image's ``/app`` locally (for sandbox emulation).

    Copies the clean fork without caches or VCS metadata, removes hidden tests and adds the files
    the image build wrote under ``/app`` (``base_generated``, e.g. an install-time
    ``_version.py``).
    """
    copy_repo(ctx.repo_dir(repo_id), dst)
    tests_all = _lines(ctx.repo_asset(repo_id, "tests_all"))
    hidden = _lines(ctx.repo_asset(repo_id, "tests_hidden"))
    ship_visible_tests(dst, tests_all, hidden)
    try:
        generated = json.loads(ctx.repo_asset(repo_id, "base_generated").read_text("utf-8"))
    except NotFoundError:  # onboarded before base_generated existed
        generated = {}
    for rel, data in sorted(generated.items()):
        target = dst / _check_rel(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(data))
    return dst


def agent_tree(task_dir: Path, ctx: AnyContext, repo_id: str, dst: Path) -> Path:
    """The agent's ``/app`` at task start: emulated base tree plus the task overlay."""
    emulate_base_tree(ctx, repo_id, dst)
    env = task_dir / "environment"
    apply_overlay(env / OVERLAY_MANIFEST, env / OVERLAY_DIR, dst)
    return dst
