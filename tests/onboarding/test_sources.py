"""Tests for reference parsing and fetching (docs/03 §1, step 1)."""

import io
import os
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from envloom.onboarding.sources import (
    GIT_TOKEN_ENV,
    FetchError,
    RepoRef,
    _git_env,
    _redact,
    _version_from_tag,
    fetch,
    parse_ref,
    scrub_url,
    tree_sha256,
)


def test_parse_ref_kinds(tmp_path: Path) -> None:
    assert parse_ref("curated:attrs") == RepoRef("curated", "attrs")
    assert parse_ref("pypi:attrs==25.1.0") == RepoRef("pypi", "attrs", "25.1.0")
    with pytest.raises(FetchError, match="pinned"):
        parse_ref("pypi:attrs")
    git = parse_ref("https://github.com/org/repo.git@v1.2")
    assert (git.kind, git.location, git.ref) == ("git", "https://github.com/org/repo.git", "v1.2")
    tok = parse_ref("https://user:secret@host.example/org/repo")
    assert tok.ref is None and "secret" not in tok.display
    ssh = parse_ref("git@github.com:org/repo.git@abc")
    assert (ssh.kind, ssh.ref) == ("git", "abc")
    assert parse_ref(str(tmp_path)).kind == "local"
    archive = tmp_path / "x.tar.gz"
    archive.write_bytes(b"")
    assert parse_ref(str(archive)).kind == "archive"
    with pytest.raises(FetchError):
        parse_ref(str(tmp_path / "missing"))
    with pytest.raises(FetchError):
        parse_ref("  ")


def test_scrub_and_redact() -> None:
    assert scrub_url("https://u:tok@github.com:443/o/r.git?x=1") == "https://github.com:443/o/r.git"
    assert scrub_url("git@github.com:o/r.git") == "github.com:o/r.git"
    assert scrub_url("relative/path") == "relative/path"
    assert _redact("fatal: https://u:tok@h/x and tok", ["tok"]) == "fatal: https://***@h/x and ***"


def test_git_env_keeps_token_out_of_args(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GIT_TOKEN_ENV, "s3cret")
    env = _git_env("https://host/org/repo", GIT_TOKEN_ENV)
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_KEY_0"] == "http.extraHeader"
    assert "s3cret" not in env["GIT_CONFIG_VALUE_0"]  # base64-encoded basic auth
    assert "GIT_CONFIG_COUNT" not in _git_env("git@host:org/repo", GIT_TOKEN_ENV)


def test_version_from_tag() -> None:
    assert _version_from_tag("v1.2.3") == "1.2.3"
    assert _version_from_tag("pyparsing_3_0_9") == "3.0.9"
    assert _version_from_tag("main") is None


def test_fetch_local_is_deterministic_and_skips_tool_state(
    minilib_copy: Path, tmp_path: Path
) -> None:
    (minilib_copy / "__pycache__").mkdir()
    (minilib_copy / "__pycache__" / "x.pyc").write_bytes(b"x")
    (minilib_copy / ".git").mkdir()
    a = fetch(parse_ref(str(minilib_copy)), tmp_path / "a")
    b = fetch(parse_ref(str(minilib_copy)), tmp_path / "b")
    assert a.archive_sha256 == b.archive_sha256 == tree_sha256(a.root)
    assert a.url == "local:minilib" and a.ref == f"sha256:{a.archive_sha256}"
    assert not (a.root / ".git").exists() and not (a.root / "__pycache__").exists()
    with pytest.raises(FetchError, match="not empty"):
        fetch(parse_ref(str(minilib_copy)), tmp_path / "a")
    with pytest.raises(FetchError, match="curated"):
        fetch(RepoRef("curated", "x"), tmp_path / "c")


def test_tree_hash_changes_with_content_and_mode(tmp_path: Path) -> None:
    (tmp_path / "f").write_text("1")
    h1 = tree_sha256(tmp_path)
    (tmp_path / "f").chmod(0o755)
    h2 = tree_sha256(tmp_path)
    (tmp_path / "l").symlink_to("f")
    assert len({h1, h2, tree_sha256(tmp_path)}) == 3


def test_fetch_archives(minilib_src: Path, tmp_path: Path) -> None:
    tgz = tmp_path / "minilib-0.1.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(minilib_src, arcname="minilib-0.1")
    got = fetch(parse_ref(str(tgz)), tmp_path / "t")
    assert (got.root / "pyproject.toml").is_file() and got.name == "minilib-0.1"
    assert got.archive_sha256 == tree_sha256(minilib_src)

    zp = tmp_path / "m.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("pkg/a.py", "x = 1\n")
        zf.writestr("b.txt", "b")
    got = fetch(parse_ref(str(zp)), tmp_path / "z")
    assert (got.root / "pkg" / "a.py").is_file()

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.py", "x")
    with pytest.raises(FetchError, match="unsafe"):
        fetch(parse_ref(str(bad)), tmp_path / "e")

    evil = tmp_path / "evil.tar"
    with tarfile.open(evil, "w") as tf:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(tarfile.TarError):
        fetch(parse_ref(str(evil)), tmp_path / "f")


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
    }
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@e", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.strip()


def test_fetch_git_pins_commit(minilib_src: Path, tmp_path: Path) -> None:
    repo = tmp_path / "upstream"
    import shutil

    shutil.copytree(minilib_src, repo)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "tag", "v0.1.0")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "NEW.txt").write_text("later")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "later")

    url = f"file://{repo}"
    tagged = fetch(parse_ref(f"{url}@v0.1.0"), tmp_path / "a")
    assert tagged.ref == first and tagged.version_hint == "0.1.0"
    assert not (tagged.root / "NEW.txt").exists() and not (tagged.root / ".git").exists()
    head = fetch(parse_ref(url), tmp_path / "b")
    assert head.ref != first and (head.root / "NEW.txt").exists()
    by_sha = fetch(parse_ref(f"{url}@{first}"), tmp_path / "c")
    assert by_sha.archive_sha256 == tagged.archive_sha256
    with pytest.raises(FetchError, match="rev-parse"):
        fetch(parse_ref(f"{url}@nope"), tmp_path / "d")
