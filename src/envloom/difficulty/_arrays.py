"""Growable numpy arrays and Gauss-Hermite helpers used by the IRT model."""

import numpy as np
import numpy.typing as npt

__all__ = ["FloatArray", "GrowFloat", "GrowInt", "IntArray", "gauss_hermite", "sigmoid", "softplus"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class GrowFloat:
    """Append-only float64 array with amortized O(1) appends; :attr:`a` is a writable view."""

    def __init__(self, data: FloatArray | None = None) -> None:
        """Create the array, optionally from existing data (copied)."""
        init = np.zeros(0) if data is None else np.asarray(data, dtype=np.float64)
        self._buf: FloatArray = np.zeros(max(16, 2 * len(init)), dtype=np.float64)
        self._buf[: len(init)] = init
        self._n = len(init)

    def __len__(self) -> int:
        """Number of elements."""
        return self._n

    @property
    def a(self) -> FloatArray:
        """Writable view of the elements."""
        return self._buf[: self._n]

    def append(self, value: float) -> int:
        """Append one value and return its index."""
        if self._n == len(self._buf):
            self._buf = np.concatenate([self._buf, np.zeros(len(self._buf), dtype=np.float64)])
        self._buf[self._n] = value
        self._n += 1
        return self._n - 1

    def extend(self, values: FloatArray) -> None:
        """Append many values."""
        need = self._n + len(values)
        if need > len(self._buf):
            grown = np.zeros(max(need, 2 * len(self._buf)), dtype=np.float64)
            grown[: self._n] = self._buf[: self._n]
            self._buf = grown
        self._buf[self._n : need] = values
        self._n = need


class GrowInt:
    """Append-only int64 array; see :class:`GrowFloat`."""

    def __init__(self, data: IntArray | None = None) -> None:
        """Create the array, optionally from existing data (copied)."""
        init = np.zeros(0, dtype=np.int64) if data is None else np.asarray(data, dtype=np.int64)
        self._buf: IntArray = np.zeros(max(16, 2 * len(init)), dtype=np.int64)
        self._buf[: len(init)] = init
        self._n = len(init)

    def __len__(self) -> int:
        """Number of elements."""
        return self._n

    @property
    def a(self) -> IntArray:
        """Writable view of the elements."""
        return self._buf[: self._n]

    def append(self, value: int) -> int:
        """Append one value and return its index."""
        if self._n == len(self._buf):
            self._buf = np.concatenate([self._buf, np.zeros(len(self._buf), dtype=np.int64)])
        self._buf[self._n] = value
        self._n += 1
        return self._n - 1

    def extend(self, values: IntArray) -> None:
        """Append many values."""
        need = self._n + len(values)
        if need > len(self._buf):
            grown = np.zeros(max(need, 2 * len(self._buf)), dtype=np.int64)
            grown[: self._n] = self._buf[: self._n]
            self._buf = grown
        self._buf[self._n : need] = values
        self._n = need


def gauss_hermite(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Nodes and log-weights to integrate ``f(eta)`` against ``N(0, 1)``.

    ``E[f(eta)] ~ sum_k exp(lw_k) f(x_k)``. One node means ``eta = 0``.
    """
    if n_nodes <= 1:
        return np.zeros(1), np.zeros(1)
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    return np.asarray(x, dtype=np.float64), np.log(np.asarray(w, dtype=np.float64))


def softplus(x: FloatArray) -> FloatArray:
    """``log(1 + exp(x))``, numerically stable."""
    return np.logaddexp(0.0, x)


def sigmoid(x: FloatArray) -> FloatArray:
    """Logistic function, numerically stable."""
    return np.exp(-np.logaddexp(0.0, -x))
