"""Step 1 of onboarding: parse a repository reference and fetch pinned source (``docs/03``).

Supported references (``docs/03`` §1, ``docs/17`` §3)::

    https://host/org/repo.git[@<tag|branch|commit>]   public or private git (also git@host:org/repo)
    pypi:<name>==<version>                           sdist from PyPI (hash-checked)
    curated:<name>                                   entry of the curated registry
    <local path>                                     a directory
    <archive>                                        .tar.gz / .tgz / .tar / .zip file

Credentials for private git repositories come only from the environment (``$ENVLOOM_GIT_TOKEN`` by
default, passed to git through ``GIT_CONFIG_*`` variables so it never appears in argument lists) or
from the system git credential helper. They are never stored, logged or written into profiles:
every URL is scrubbed of user info before it is recorded, and git's output is redacted.
"""

import base64
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from envloom.errors import EnvloomError

__all__ = [
    "FetchError",
    "FetchedSource",
    "RepoRef",
    "fetch",
    "parse_ref",
    "scrub_url",
    "tree_sha256",
]

logger = logging.getLogger(__name__)

RefKind = Literal["git", "local", "archive", "pypi", "curated"]

#: Environment variable holding a token for private HTTPS git remotes [DEFAULT].
GIT_TOKEN_ENV = "ENVLOOM_GIT_TOKEN"

#: Directory and file names never copied out of a fetched tree (tool state, not source).
IGNORED_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        ".eggs",
        ".DS_Store",
        ".coverage",
        "node_modules",
    }
)
_IGNORED_SUFFIXES = (".pyc", ".pyo", ".egg-info")
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip", ".tar.bz2", ".tar.xz")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_S = 900.0


class FetchError(EnvloomError):
    """A repository reference could not be parsed or fetched."""


@dataclass(frozen=True, slots=True)
class RepoRef:
    """A parsed repository reference."""

    kind: RefKind
    location: str
    """URL, path, ``pypi`` name or curated name (may contain credentials for git; never logged)."""
    ref: str | None = None
    """Requested tag/branch/commit (git), version (pypi), or ``None``."""
    name: str | None = None
    """Display name override (curated entries)."""

    @property
    def display(self) -> str:
        """Reference text safe for logs and profiles."""
        loc = scrub_url(self.location) if self.kind == "git" else self.location
        return f"{loc}@{self.ref}" if self.ref else loc


@dataclass(frozen=True, slots=True)
class FetchedSource:
    """A fetched, pinned source tree in a local directory."""

    root: Path
    url: str
    """Scrubbed source URL recorded in ``SourceRef.url`` (no credentials, no host paths)."""
    ref: str
    """Pinned ref: a commit SHA (git), ``<name>==<version>`` (pypi) or ``sha256:<tree hash>``."""
    archive_sha256: str
    name: str
    version_hint: str | None = None
    """Version string derived from a tag, used for build tools that need one (setuptools-scm)."""


def parse_ref(text: str) -> RepoRef:
    """Parse a reference string (see module docstring).

    Raises:
        FetchError: If the reference is malformed.
    """
    text = text.strip()
    if not text:
        raise FetchError("empty repository reference")
    if text.startswith("curated:"):
        return RepoRef("curated", text.removeprefix("curated:"))
    if text.startswith("pypi:"):
        spec = text.removeprefix("pypi:")
        name, sep, version = spec.partition("==")
        if not sep or not name or not version:
            raise FetchError(f"pypi refs must be pinned as pypi:<name>==<version>, got {text!r}")
        return RepoRef("pypi", name.strip(), version.strip())
    if _looks_like_git(text):
        location, ref = _split_git_ref(text)
        return RepoRef("git", location, ref)
    path = Path(text).expanduser()
    if path.is_file() and text.endswith(_ARCHIVE_SUFFIXES):
        return RepoRef("archive", str(path.resolve()))
    if path.is_dir():
        return RepoRef("local", str(path.resolve()))
    raise FetchError(f"{text!r} is not a git URL, pypi:/curated: ref, directory or archive")


def _looks_like_git(text: str) -> bool:
    return (
        text.startswith(("https://", "http://", "ssh://", "git://", "file://"))
        or re.match(r"^[\w.-]+@[\w.-]+:", text) is not None
    )


def _split_git_ref(text: str) -> tuple[str, str | None]:
    # ``@ref`` suffix after the path; user info (``user@host``) comes before the host, so only
    # split on an ``@`` that follows the last ``/``.
    head, slash, tail = text.rpartition("/")
    if slash and "@" in tail:
        name, _, ref = tail.partition("@")
        return f"{head}/{name}", ref or None
    return text, None


def scrub_url(url: str) -> str:
    """Remove user info (credentials) and query strings from a URL."""
    if re.match(r"^[\w.-]+@[\w.-]+:", url):  # scp-like ssh syntax: git@host:org/repo
        return url.split("@", 1)[1]
    parts = urllib.parse.urlsplit(url)
    if not parts.scheme:
        return url
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def _repo_name(location: str) -> str:
    base = PurePosixPath(urllib.parse.urlsplit(location).path or location).name
    base = base.split(":")[-1]
    return base.removesuffix(".git") or "repo"


def fetch(ref: RepoRef, dest: Path, *, token_env: str = GIT_TOKEN_ENV) -> FetchedSource:
    """Fetch ``ref`` into the empty or missing directory ``dest`` and pin it.

    Raises:
        FetchError: If fetching fails.
    """
    if dest.exists() and any(dest.iterdir()):
        raise FetchError(f"fetch destination {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    match ref.kind:
        case "git":
            return _fetch_git(ref, dest, token_env)
        case "local":
            src = Path(ref.location)
            _copy_tree(src, dest)
            digest = tree_sha256(dest)
            return FetchedSource(
                dest, f"local:{src.name}", f"sha256:{digest}", digest, ref.name or src.name
            )
        case "archive":
            _extract_archive(Path(ref.location), dest)
            digest = tree_sha256(dest)
            name = ref.name or _strip_archive_suffix(Path(ref.location).name)
            return FetchedSource(dest, f"archive:{name}", f"sha256:{digest}", digest, name)
        case "pypi":
            return _fetch_pypi(ref, dest)
        case "curated":
            raise FetchError("resolve curated refs with envloom.onboarding.curated first")


def _strip_archive_suffix(name: str) -> str:
    for suffix in _ARCHIVE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


# ------------------------------------------------------------------------------------------ git
def _git_env(location: str, token_env: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "HOME", "SSH_AUTH_SOCK", "GIT_SSH_COMMAND", "USER", "TMPDIR", "LANG"}
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "echo"  # never block on a password prompt
    token = os.environ.get(token_env)
    if token and location.startswith("https://"):
        # Config through the environment keeps the token out of argument lists and of .git/config.
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {basic}"
    return env


def _run_git(args: list[str], *, cwd: Path, env: dict[str, str], secrets: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FetchError("git is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise FetchError(f"git {args[0]} timed out after {_GIT_TIMEOUT_S:.0f}s") from exc
    if proc.returncode != 0:
        raise FetchError(f"git {args[0]} failed: {_redact(proc.stderr.strip(), secrets)[-2000:]}")
    return proc.stdout


def _redact(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return re.sub(r"(https?://)[^/@\s]+@", r"\1***@", text)


def _fetch_git(ref: RepoRef, dest: Path, token_env: str) -> FetchedSource:
    env = _git_env(ref.location, token_env)
    userinfo = urllib.parse.urlsplit(ref.location).password or ""
    secrets = [os.environ.get(token_env, ""), userinfo]
    with tempfile.TemporaryDirectory(prefix="envloom-git-") as tmp:
        clone = Path(tmp) / "clone"
        _run_git(
            ["clone", "--quiet", "--filter=blob:none", "--no-checkout", ref.location, str(clone)],
            cwd=Path(tmp),
            env=env,
            secrets=secrets,
        )
        target = ref.ref or "HEAD"
        if ref.ref and not _SHA_RE.match(ref.ref):
            target = f"{ref.ref}^{{commit}}"
        commit = _run_git(
            ["rev-parse", "--verify", target], cwd=clone, env=env, secrets=secrets
        ).strip()
        _run_git(
            ["-c", "advice.detachedHead=false", "checkout", "--quiet", commit],
            cwd=clone,
            env=env,
            secrets=secrets,
        )
        version = None
        if ref.ref and not _SHA_RE.match(ref.ref):
            version = _version_from_tag(ref.ref)
        _copy_tree(clone, dest)
    digest = tree_sha256(dest)
    name = ref.name or _repo_name(ref.location)
    return FetchedSource(dest, scrub_url(ref.location), commit, digest, name, version)


def _version_from_tag(tag: str) -> str | None:
    match = re.search(r"(\d+(?:[._]\d+)+(?:[.-]?(?:post|dev|a|b|rc)\d*)?)$", tag)
    return match.group(1).replace("_", ".") if match else None


# ----------------------------------------------------------------------------------------- pypi
def _fetch_pypi(ref: RepoRef, dest: Path) -> FetchedSource:
    assert ref.ref is not None
    api = f"https://pypi.org/pypi/{urllib.parse.quote(ref.location)}/{urllib.parse.quote(ref.ref)}/json"
    try:
        with urllib.request.urlopen(api, timeout=60) as resp:
            meta = json.loads(resp.read())
    except OSError as exc:
        raise FetchError(f"cannot query PyPI for {ref.location}=={ref.ref}: {exc}") from exc
    sdists = [u for u in meta.get("urls", []) if u.get("packagetype") == "sdist"]
    if not sdists:
        raise FetchError(f"{ref.location}=={ref.ref} has no sdist on PyPI; use its git repository")
    sdist = sdists[0]
    try:
        with urllib.request.urlopen(sdist["url"], timeout=300) as resp:
            data = resp.read()
    except OSError as exc:
        raise FetchError(f"cannot download {sdist['url']}: {exc}") from exc
    if hashlib.sha256(data).hexdigest() != sdist["digests"]["sha256"]:
        raise FetchError(f"sha256 mismatch for {sdist['url']}")
    with tempfile.TemporaryDirectory(prefix="envloom-sdist-") as tmp:
        archive = Path(tmp) / sdist["filename"]
        archive.write_bytes(data)
        _extract_archive(archive, dest)
    digest = tree_sha256(dest)
    name = ref.name or ref.location
    return FetchedSource(
        dest, f"pypi:{ref.location}", f"{ref.location}=={ref.ref}", digest, name, ref.ref
    )


# ------------------------------------------------------------------------------------ archives
def _extract_archive(archive: Path, dest: Path) -> None:
    """Extract safely (no absolute paths, ``..`` or links leaving the tree); strip one top dir."""
    with tempfile.TemporaryDirectory(prefix="envloom-extract-") as tmp:
        out = Path(tmp) / "x"
        out.mkdir()
        name = archive.name
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    _check_member(member)
                zf.extractall(out)
        elif name.endswith(_ARCHIVE_SUFFIXES):
            with tarfile.open(archive) as tf:
                tf.extractall(out, filter="data")
        else:
            raise FetchError(f"unsupported archive type: {archive.name}")
        entries = [p for p in out.iterdir() if p.name not in IGNORED_NAMES]
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else out
        _copy_tree(root, dest)


def _check_member(member: str) -> None:
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts:
        raise FetchError(f"unsafe archive member: {member!r}")


# --------------------------------------------------------------------------------------- trees
def _ignored(name: str) -> bool:
    return name in IGNORED_NAMES or name.endswith(_IGNORED_SUFFIXES)


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy ``src`` into ``dest`` without VCS/tool state; symlinks are kept as links."""

    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if _ignored(n)}

    shutil.copytree(src, dest, symlinks=True, ignore=ignore, dirs_exist_ok=True)


def tree_sha256(root: Path) -> str:
    """Deterministic SHA-256 of a source tree.

    Equals the SHA-256 of an uncompressed tar of the tree with sorted members, zeroed
    mtimes/owners and normalized modes (0644, or 0755 for executables), so the value is a real
    archive hash that anyone can recompute (``docs/09`` §3).
    """
    sink = _HashSink()
    with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:  # type: ignore[call-overload]  # any object with write() works in stream mode
        for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
            rel = path.relative_to(root)
            if any(_ignored(part) for part in rel.parts):
                continue
            info = tarfile.TarInfo(rel.as_posix())
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if path.is_symlink():
                info.type = tarfile.SYMTYPE
                info.linkname = str(path.readlink())
                info.mode = 0o777
                tar.addfile(info)
            elif path.is_dir():
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            elif path.is_file():
                data = path.read_bytes()
                info.size = len(data)
                info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                tar.addfile(info, io.BytesIO(data))
    return sink.hexdigest()


class _HashSink:
    """Write-only file object that hashes what is written (streams large trees)."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self._h.update(data)
        return len(data)

    def hexdigest(self) -> str:
        return self._h.hexdigest()
