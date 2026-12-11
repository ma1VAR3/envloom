"""Storage factories referenced by :mod:`envloom.plugins` (``backends.storage``, ``docs/12``).

Storage factories are called as ``factory(url=<workspace location>, local_cache=<cache>,
**options)``.
"""

import importlib.util
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from envloom.errors import ConfigError
from envloom.storage.cache import WorkingSetCache
from envloom.storage.fsspec_storage import FsspecStorage
from envloom.storage.local import LocalStorage

__all__ = [
    "SECRET_OPTION_NAMES",
    "check_no_secrets",
    "fsspec_storage",
    "is_local_location",
    "local_path_of",
    "local_storage",
    "s3_storage",
]

#: Option names that carry credentials. They are refused in configuration (which is stored in
#: ``envloom.yaml``); pass them per workspace through ``WorkspaceCredentials`` instead, or rely on
#: the storage library's credential chain.
SECRET_OPTION_NAMES = frozenset(
    {
        "key",
        "secret",
        "token",
        "password",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "account_key",
        "sas_token",
        "client_secret",
        "credentials",
    }
)


def check_no_secrets(options: dict[str, Any], where: str) -> None:
    """Raise :class:`ConfigError` if ``options`` contains credential-like keys."""
    bad = sorted(SECRET_OPTION_NAMES.intersection(options))
    if bad:
        raise ConfigError(
            f"{where} must not contain credentials ({', '.join(bad)}); pass them per workspace "
            "through WorkspaceCredentials(storage_options=...) or the storage library's "
            "credential chain instead"
        )


def is_local_location(location: str) -> bool:
    """Whether ``location`` is a plain path or a ``file://`` URL."""
    return "://" not in location or location.startswith("file://")


def local_path_of(location: str) -> Path:
    """The local path named by a plain path or ``file://`` URL."""
    if location.startswith("file://"):
        return Path(unquote(urlsplit(location).path))
    return Path(location)


def local_storage(
    url: str, local_cache: WorkingSetCache | None = None, **options: Any
) -> LocalStorage:
    """Factory for ``kind: local`` (takes no options)."""
    if options:
        raise ConfigError(f"backends.storage kind 'local' takes no options, got {sorted(options)}")
    if not is_local_location(url):
        raise ConfigError(
            f"backends.storage kind 'local' needs a local path, got {url!r}; "
            "use kind 's3' (or another fsspec protocol) for remote workspaces"
        )
    return LocalStorage(local_path_of(url), local_cache=local_cache)


def fsspec_storage(
    url: str, local_cache: WorkingSetCache | None = None, **options: Any
) -> FsspecStorage:
    """Factory for any fsspec protocol (``gs``, ``az``, ``memory``, …).

    ``options`` may contain per-workspace credentials: :func:`envloom.plugins.build_storage`
    refuses them in configuration before merging in ``WorkspaceCredentials``.
    """
    try:
        return FsspecStorage(url, local_cache=local_cache, **options)
    except ImportError as exc:
        raise ConfigError(f"storage URL {url!r} needs an extra package: {exc}") from exc
    except ValueError as exc:
        raise ConfigError(f"unsupported storage URL {url!r}: {exc}") from exc


def s3_storage(
    url: str, local_cache: WorkingSetCache | None = None, **options: Any
) -> FsspecStorage:
    """Factory for ``kind: s3``: any S3-compatible store (``endpoint_url`` in options)."""
    if not url.startswith(("s3://", "s3a://")):
        raise ConfigError(f"backends.storage kind 's3' needs an s3:// URL, got {url!r}")
    if importlib.util.find_spec("s3fs") is None:
        raise ConfigError("S3 storage needs the 's3' extra: pip install 'envloom[s3]'")
    return fsspec_storage(url, local_cache, **options)
