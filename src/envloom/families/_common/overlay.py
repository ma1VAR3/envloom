"""Thin per-task overlays on top of the repository base image.

The repository base image holds the clean fork at ``/app`` (visible tests only, no ``.git``, no
bytecode). A task only ships what differs: **whole replacement files** (never diffs, which would
reveal original bodies or withheld tests) and paths to delete. The manifest shape is shared with
the family-agnostic ``envloom.materialize`` overlay helpers and must stay identical to them.
"""

import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from envloom.families._common.harbor import TaskFiles
from envloom.families._common.repo import Tree
from envloom.ids import sha256_hex
from envloom.materialize.overlay import OverlayFile, OverlayManifest

__all__ = [
    "OverlayFile",
    "OverlayManifest",
    "add_overlay",
    "apply_overlay",
    "build_overlay",
    "overlay_dockerfile_lines",
]

REPO_ROOT = "/app"


# The manifest models are shared with every family (envloom.materialize.overlay).


def build_overlay(
    base: Tree,
    desired: Tree,
    *,
    base_image: str,
    repo_asset_version: str,
) -> tuple[OverlayManifest, Tree]:
    """The overlay turning ``base`` into ``desired`` (changed or new files, deleted paths)."""
    files: Tree = {rel: desired[rel] for rel in sorted(desired) if base.get(rel) != desired[rel]}
    manifest = OverlayManifest(
        base_image=base_image,
        repo_asset_version=repo_asset_version,
        files=[
            OverlayFile(path=rel, sha256=sha256_hex(data), mode=0o755 if exe else 0o644)
            for rel, (data, exe) in sorted(files.items())
        ],
        delete=sorted(rel for rel in base if rel not in desired),
    )
    return manifest, files


def add_overlay(task: TaskFiles, prefix: str, manifest: OverlayManifest, files: Tree) -> None:
    """Write ``<prefix>/overlay.json`` and ``<prefix>/overlay/<path>`` into a task tree."""
    task.add(f"{prefix}/overlay.json", manifest.canonical_json())
    task.add_tree(f"{prefix}/overlay", files)


def overlay_dockerfile_lines(manifest: OverlayManifest) -> list[str]:
    """Dockerfile instructions applying an overlay whose files sit in ``overlay/``."""
    root = manifest.repo_root.rstrip("/")
    lines = []
    if manifest.files:
        lines.append(f"COPY overlay/ {root}/")
    if manifest.delete:
        targets = " ".join(shlex.quote(f"{root}/{p}") for p in manifest.delete)
        lines.append(f"RUN rm -f -- {targets}")
    return lines


def apply_overlay(
    root: Path, overlay_dir: Path, manifest: OverlayManifest | Mapping[str, object]
) -> None:
    """Apply an overlay to a local copy of the repository at ``root`` (container emulation)."""
    m = (
        manifest
        if isinstance(manifest, OverlayManifest)
        else OverlayManifest.model_validate(manifest)
    )
    for f in m.files:
        dst = root / f.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((overlay_dir / f.path).read_bytes())
        dst.chmod(f.mode)
    for rel in m.delete:
        (root / rel).unlink(missing_ok=True)


def tree_paths(tree: Tree, prefixes: Sequence[str]) -> list[str]:
    """Paths of ``tree`` equal to or below any of ``prefixes``."""
    return sorted(
        p for p in tree if any(p == q or p.startswith(q.rstrip("/") + "/") for q in prefixes)
    )
