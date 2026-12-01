"""Canonical JSON, content hashing and identifier construction.

Implements the identifier scheme in ``docs/02-concepts-and-data-model.md`` §2. Every ID that
names an artifact is derived from content, so rebuilding the same inputs yields the same IDs
(D-10).
"""

import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "canonical_json",
    "make_packet_id",
    "make_repo_asset_version",
    "make_repo_id",
    "make_session_id",
    "make_task_id",
    "make_unit_id",
    "make_variant_id",
    "sha256_hex",
    "slugify",
]

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SLUG_RE = re.compile(r"[^a-z0-9]+")

#: File names never included in a task's content hash (written at run time or by tooling).
VOLATILE_TASK_FILES: frozenset[str] = frozenset({".DS_Store", "__pycache__"})


def canonical_json(obj: Any) -> bytes:
    """Serialize ``obj`` to canonical JSON bytes.

    UTF-8, sorted keys, no insignificant whitespace, floats via Python ``repr`` (the
    ``json`` default), and NaN/Infinity rejected because they have no portable JSON
    representation.

    Args:
        obj: A JSON-compatible value (dicts, lists, strings, numbers, booleans, ``None``).

    Returns:
        The canonical encoding.

    Raises:
        ValueError: If ``obj`` contains NaN or infinite floats.
        TypeError: If ``obj`` contains values JSON cannot encode.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def slugify(name: str) -> str:
    """Lowercase ``name`` and collapse non-alphanumerics to single hyphens."""
    return _SLUG_RE.sub("-", name.lower()).strip("-") or "repo"


def make_repo_id(name: str, source_url: str, ref: str, archive_sha256: str) -> str:
    """Build a repo ID ``r-<slug>-<sha8>`` from its pinned source."""
    digest = sha256_hex(canonical_json([source_url, ref, archive_sha256]))
    return f"r-{slugify(name)}-{digest[:8]}"


def make_repo_asset_version(profile: Mapping[str, Any], onboarding_version: str) -> str:
    """Build a repo asset version ``ra-<sha12>`` from profile content and onboarder version."""
    digest = sha256_hex(canonical_json({"profile": profile, "onboarding": onboarding_version}))
    return f"ra-{digest[:12]}"


def make_unit_id(repo_asset_version: str, family: str, payload: Mapping[str, Any]) -> str:
    """Build a unit ID ``u-<sha12>`` from the behavior-defining unit payload."""
    digest = sha256_hex(
        canonical_json({"rav": repo_asset_version, "family": family, "payload": payload})
    )
    return f"u-{digest[:12]}"


def make_variant_id(
    repo_asset_version: str,
    family: str,
    family_version: str,
    unit_ids: Iterable[str],
    knobs: Mapping[str, Any],
) -> str:
    """Build a variant spec ID ``vs-<sha16>``; unit order does not matter."""
    body = {
        "repo_asset_version": repo_asset_version,
        "family": family,
        "family_version": family_version,
        "unit_ids": sorted(set(unit_ids)),
        "knobs": dict(knobs),
    }
    return f"vs-{sha256_hex(canonical_json(body))[:16]}"


def make_task_id(task_dir: Path) -> str:
    """Build a task ID ``t-<sha16>`` from a materialized task directory tree.

    The hash covers sorted relative POSIX paths and file bytes. Volatile files are skipped.
    Symlinks are hashed by their target text so the hash never depends on files outside the
    tree.
    """
    root = task_dir.resolve()
    h = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root)
        if any(part in VOLATILE_TASK_FILES for part in rel.parts):
            continue
        if path.is_symlink():
            h.update(
                b"L\0" + rel.as_posix().encode() + b"\0" + str(path.readlink()).encode() + b"\0"
            )
        elif path.is_file():
            h.update(b"F\0" + rel.as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return f"t-{h.hexdigest()[:16]}"


def make_packet_id(name: str, lockfile_sha256: str) -> str:
    """Build a packet ID ``p-<name>-<sha12>`` from the export name and lockfile hash."""
    return f"p-{slugify(name)}-{lockfile_sha256[:12]}"


def make_session_id(timestamp_ms: int | None = None, randomness: bytes | None = None) -> str:
    """Build a time-sortable session ID ``s-<ULID>``.

    Session IDs name runs, not artifacts, so they may use the clock; the session's *seed* is
    what makes its decisions reproducible.

    Args:
        timestamp_ms: Milliseconds since the Unix epoch (defaults to now).
        randomness: 10 random bytes (defaults to ``os.urandom``); pass fixed bytes in tests.
    """
    ts = int(time.time() * 1000) if timestamp_ms is None else timestamp_ms
    rnd = os.urandom(10) if randomness is None else randomness
    if len(rnd) != 10:
        raise ValueError("randomness must be exactly 10 bytes")
    value = (ts << 80) | int.from_bytes(rnd, "big")
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "s-" + "".join(reversed(chars))
