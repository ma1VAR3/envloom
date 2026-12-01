"""Validation of storage keys (``docs/17`` §2.1).

Keys are POSIX-style relative strings. Rejecting absolute paths, ``..`` segments and backslashes
keeps every implementation inside its root, whatever the backend.
"""

from envloom.errors import EnvloomError

__all__ = ["BLOB_PREFIX", "InvalidKeyError", "check_key", "check_prefix"]

#: Prefix of content-addressed blobs.
BLOB_PREFIX = "blobs/"


class InvalidKeyError(EnvloomError, ValueError):
    """A storage key is empty, absolute, or escapes the storage root."""


def check_key(key: str) -> str:
    """Return ``key`` if it is a valid object key.

    Raises:
        InvalidKeyError: If the key is empty, absolute, ends with ``/``, contains a backslash, an
            empty segment, or a ``.``/``..`` segment.
    """
    if not key or key.startswith("/") or key.endswith("/") or "\\" in key:
        raise InvalidKeyError(f"invalid storage key {key!r}: use a relative POSIX path")
    if any(part in {"", ".", ".."} for part in key.split("/")):
        raise InvalidKeyError(f"invalid storage key {key!r}: empty, '.' or '..' segment")
    return key


def check_prefix(prefix: str) -> str:
    """Return ``prefix`` if it is a valid listing prefix (``""`` lists everything).

    A prefix is matched as a plain string, like object stores do: ``"repos/r-a"`` also matches
    ``"repos/r-ab/x"``. End it with ``/`` to restrict it to one "directory".
    """
    if prefix == "":
        return prefix
    body = prefix[:-1] if prefix.endswith("/") else prefix
    check_key(body)
    return prefix
