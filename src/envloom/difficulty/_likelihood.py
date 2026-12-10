"""Rollout likelihood with a Gaussian rollout effect integrated by Gauss-Hermite (``docs/06`` §2).

For rollout ``r`` with unit observations ``i in r`` (outcome ``y_i in [0, 1]``) and base logits
``z_i`` (everything except the rollout effect ``eta_r``)::

    L_r = sum_k w_k prod_{iinr} sigma(z_i + s*x_k)^{y_i} (1 - sigma(z_i + s*x_k))^{1 - y_i}

Observations of one rollout are stored contiguously, so per-rollout sums are ``reduceat``s.
The derivatives below are exact for the mixture: with node posteriors ``pi_rk``,

* ``d log L_r / dz_i = sum_k pi_rk (y_i - p_ik)`` (per observation, ``G_i``),
* ``d^2 log L_r / dz_i^2 = sum_k pi_rk [-p(1-p) + (y-p)^2] - G_i^2`` (one parameter per
  observation),
* for a shift shared by the whole rollout (theta, ``c_t``):
  ``sum_k pi_rk (h_k + g_k^2) - g_r^2`` with
  ``g_k = sum_i (y_i - p_ik)`` and ``h_k = -sum_i p_ik (1 - p_ik)``.
"""

from dataclasses import dataclass

import numpy as np

from envloom.difficulty._arrays import FloatArray, IntArray

__all__ = ["RolloutTerms", "rollout_terms"]

#: Observations per chunk; bounds peak memory to a few (chunk x nodes) float64 temporaries.
_CHUNK_OBS = 1 << 17


@dataclass(slots=True)
class RolloutTerms:
    """Per-rollout log-likelihoods and derivatives (see module docstring)."""

    log_lik: FloatArray
    """``log L_r`` per rollout."""
    grad_obs: FloatArray
    """``G_i`` per observation."""
    hess_obs: FloatArray | None
    """Diagonal second derivative per observation (if requested)."""
    grad_rollout: FloatArray
    """``g_r = sum_{iinr} G_i`` per rollout."""
    hess_rollout: FloatArray | None
    """Second derivative w.r.t. a rollout-wide shift (if requested)."""


def _chunks(starts: IntArray, n_obs: int) -> list[tuple[int, int]]:
    """Split rollouts ``[r0, r1)`` so each chunk has about ``_CHUNK_OBS`` observations."""
    out: list[tuple[int, int]] = []
    n_roll = len(starts)
    r0 = 0
    while r0 < n_roll:
        target = starts[r0] + _CHUNK_OBS
        r1 = int(np.searchsorted(starts, target, side="right"))
        r1 = max(r1, r0 + 1)
        out.append((r0, min(r1, n_roll)))
        r0 = r1
    return out


def rollout_terms(
    z: FloatArray,
    y: FloatArray,
    starts: IntArray,
    nodes: FloatArray,
    log_weights: FloatArray,
    scale: float | FloatArray,
    *,
    hessian: bool = False,
) -> RolloutTerms:
    """Evaluate the rollout likelihood and its derivatives.

    Args:
        z: Base logit per observation (``N``), contiguous per rollout.
        y: Outcome per observation in ``[0, 1]``.
        starts: Index of each rollout's first observation (``R``, strictly increasing, from 0).
        nodes: Standard-normal quadrature nodes ``x_k``.
        log_weights: Log quadrature weights.
        scale: Rollout-effect standard deviation ``s`` (scalar or per rollout).
        hessian: Also compute second derivatives.
    """
    n_obs, n_roll = len(z), len(starts)
    lens = np.diff(np.append(starts, n_obs))
    log_lik = np.empty(n_roll)
    grad_obs = np.empty(n_obs)
    grad_roll = np.empty(n_roll)
    hess_obs = np.empty(n_obs) if hessian else None
    hess_roll = np.empty(n_roll) if hessian else None
    scale_arr = np.broadcast_to(np.asarray(scale, dtype=np.float64), (n_roll,))
    for r0, r1 in _chunks(starts, n_obs):
        o0 = int(starts[r0])
        o1 = int(starts[r1]) if r1 < n_roll else n_obs
        local_starts = starts[r0:r1] - o0
        rid = np.repeat(np.arange(r1 - r0), lens[r0:r1])
        shift = scale_arr[r0:r1][rid, None] * nodes[None, :]
        zz = z[o0:o1, None] + shift
        # softplus and sigmoid from one exp: ~2x faster than logaddexp + exp on large arrays.
        e = np.exp(-np.abs(zz))
        sp = np.maximum(zz, 0.0) + np.log1p(e)
        inv = 1.0 / (1.0 + e)
        p = np.where(zz >= 0.0, inv, e * inv)
        yy = y[o0:o1, None]
        node_ll = np.add.reduceat(yy * zz - sp, local_starts, axis=0)
        m = node_ll + log_weights[None, :]
        mx = m.max(axis=1, keepdims=True)
        e = np.exp(m - mx)
        tot = e.sum(axis=1)
        log_lik[r0:r1] = mx[:, 0] + np.log(tot)
        pi = e / tot[:, None]
        resid = yy - p
        pio = pi[rid]
        g = (pio * resid).sum(axis=1)
        grad_obs[o0:o1] = g
        grad_roll[r0:r1] = np.add.reduceat(g, local_starts)
        if hess_obs is not None and hess_roll is not None:
            pq = p * (1.0 - p)
            hess_obs[o0:o1] = (pio * (resid * resid - pq)).sum(axis=1) - g * g
            gk = np.add.reduceat(resid, local_starts, axis=0)
            hk = -np.add.reduceat(pq, local_starts, axis=0)
            gr = grad_roll[r0:r1]
            hess_roll[r0:r1] = (pi * (hk + gk * gk)).sum(axis=1) - gr * gr
    return RolloutTerms(log_lik, grad_obs, hess_obs, grad_roll, hess_roll)
