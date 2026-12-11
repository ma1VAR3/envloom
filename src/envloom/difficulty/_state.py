"""Helpers to (de)serialize model state as exact, compact JSON values."""

import base64
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from pydantic import JsonValue

__all__ = [
    "StateError",
    "decode_array",
    "encode_array",
    "get_dict",
    "get_float",
    "get_int",
    "get_list",
    "get_str",
]


class StateError(ValueError):
    """A difficulty-model state dict is malformed or from an incompatible version."""


def encode_array(arr: npt.NDArray[np.generic]) -> dict[str, JsonValue]:
    """Encode an array as little-endian bytes in base64 (bit-exact round trip)."""
    a = np.ascontiguousarray(arr)
    dtype = a.dtype.newbyteorder("<")
    return {
        "dtype": dtype.str,
        "shape": list(a.shape),
        "data": base64.b64encode(a.astype(dtype, copy=False).tobytes()).decode("ascii"),
    }


def decode_array(value: JsonValue) -> npt.NDArray[np.generic]:
    """Inverse of :func:`encode_array` (returns a writable copy)."""
    if not isinstance(value, dict):
        raise StateError("encoded array must be an object")
    dtype, shape, data = value.get("dtype"), value.get("shape"), value.get("data")
    if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(data, str):
        raise StateError("encoded array needs dtype, shape and data")
    dims = tuple(int(d) for d in shape if isinstance(d, int))
    raw = np.frombuffer(base64.b64decode(data), dtype=np.dtype(dtype))
    return raw.reshape(dims).astype(np.dtype(dtype).newbyteorder("="), copy=True)


def _get(state: Mapping[str, JsonValue], key: str) -> JsonValue:
    if key not in state:
        raise StateError(f"state is missing key {key!r}")
    return state[key]


def get_float(state: Mapping[str, JsonValue], key: str) -> float:
    """Return ``state[key]`` as a float."""
    value = _get(state, key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StateError(f"state[{key!r}] must be a number")
    return float(value)


def get_int(state: Mapping[str, JsonValue], key: str) -> int:
    """Return ``state[key]`` as an int."""
    value = _get(state, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise StateError(f"state[{key!r}] must be an integer")
    return value


def get_str(state: Mapping[str, JsonValue], key: str) -> str:
    """Return ``state[key]`` as a string."""
    value = _get(state, key)
    if not isinstance(value, str):
        raise StateError(f"state[{key!r}] must be a string")
    return value


def get_list(state: Mapping[str, JsonValue], key: str) -> list[JsonValue]:
    """Return ``state[key]`` as a list."""
    value = _get(state, key)
    if not isinstance(value, list):
        raise StateError(f"state[{key!r}] must be a list")
    return value


def get_dict(state: Mapping[str, JsonValue], key: str) -> dict[str, JsonValue]:
    """Return ``state[key]`` as an object."""
    value = _get(state, key)
    if not isinstance(value, dict):
        raise StateError(f"state[{key!r}] must be an object")
    return value
