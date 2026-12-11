"""Unit-level IRT difficulty model ``irt_v1`` (``docs/06``, D-07).

Unit success for policy version ``v``, unit ``u`` and a rollout ``r`` on spec ``s``::

    logit q = theta_v - b_u + beta_f*phi_f(k_s) - lambda_f*g(n_s) + c_{t(s)} + eta_r

with theta on a random-walk chain over versions, ``b_u ~ N(w_f*x_u + rho_repo, sigma_b^2)``,
sign-constrained knob effects, a non-negative load term, a per-task residual ``c_t`` and a
Gaussian rollout effect ``eta_r`` integrated by Gauss-Hermite quadrature. Task-level composition
rules ``all``, ``fraction`` and ``opaque`` follow ``docs/06`` §2.2; ``all`` multiplies by a small
logistic "no regression" sub-model.

Learning: :meth:`IrtModel.observe` runs a fast online update (1-D Newton for each touched theta_v,
assumed-density-filtering diagonal updates of touched ``b_u`` and ``c_t``) and triggers a full MAP
refit (:mod:`envloom.difficulty._refit`) every ``refit_every_unit_obs`` unit observations and on
:meth:`IrtModel.advance`.

The model is not thread-safe: callers serialize ``observe``/``advance``/``refit`` (a session may
run :meth:`IrtModel.refit` in a worker thread on a copy restored from :meth:`state_dict`).
"""

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from pydantic import JsonValue
from scipy.stats import beta as beta_dist

from envloom.config.models import DifficultyConfig
from envloom.difficulty._arrays import (
    FloatArray,
    GrowFloat,
    GrowInt,
    IntArray,
    gauss_hermite,
    sigmoid,
    softplus,
)
from envloom.difficulty._likelihood import rollout_terms
from envloom.difficulty._refit import RefitData, RefitParams, run_refit
from envloom.difficulty._state import (
    StateError,
    decode_array,
    encode_array,
    get_dict,
    get_int,
    get_list,
    get_str,
)
from envloom.difficulty.base import FitReport, Prediction
from envloom.difficulty.fallback import BetaFallback, MisfitGuard
from envloom.difficulty.info import (
    CompositionName,
    FamilyMeta,
    StaticUnitInfo,
    UnitInfo,
    encode_features,
    encode_knobs,
)
from envloom.difficulty.outcomes import pass_outcome
from envloom.difficulty.prior import FamilyPrior, GlobalPrior, KnobPrior
from envloom.errors import ConfigError, NotFoundError
from envloom.families.base import KnobDirection
from envloom.schemas._base import KnobValue
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng

__all__ = ["IrtModel", "IrtPosteriorSample", "SpecLike", "UnitPrediction"]

logger = logging.getLogger(__name__)

_STATE_FORMAT = "irt_v1/1"

#: Default posterior draws per :meth:`IrtModel.predict` call [DEFAULT].
PREDICT_SAMPLES = 256

#: Pseudo-rollouts of the IRT prediction when blending with the Beta fallback [DEFAULT]: the
#: blend weight of the Beta posterior is ``n / (n + 4)`` for ``n`` observed rollouts of the task.
BLEND_PSEUDO_ROLLOUTS = 4.0

# Prior means of population parameters [DEFAULT] (sds in envloom.difficulty._refit).
_KNOB_RAW_MEAN_SIGNED = -1.0  # softplus(-1) ~ 0.31 logits per knob unit
_LOAD_RAW_MEAN = -1.0  # lambda ~ 0.31
_REG_INTERCEPT_MEAN = 4.0  # P(no regression) ~ 0.98 before data
_REG_SLOPE_RAW_MEAN = -2.0  # gamma_v, gamma_n ~ 0.13

_ONLINE_NEWTON_STEPS = 4
_MAX_NEWTON_STEP = 1.0

_SIGN: dict[KnobDirection, int] = {"harder_up": -1, "harder_down": 1, "unknown": 0}


class SpecLike(Protocol):
    """What batched queries read from a spec: a :class:`VariantSpec` or a cheap draft of one.

    A draft whose ``variant_id`` the model has never observed (e.g. ``""``) is predicted as an
    unobserved task, exactly like an unbuilt :class:`VariantSpec` (the teacher's subset search
    queries thousands of drafts per proposal without hashing them, ``docs/07`` §6).
    """

    @property
    def variant_id(self) -> str:
        """Content ID (or ``""`` for a draft)."""
        ...

    @property
    def repo_id(self) -> str:
        """Repository of the units."""
        ...

    @property
    def family(self) -> str:
        """Family name."""
        ...

    @property
    def unit_ids(self) -> Sequence[str]:
        """Unit IDs."""
        ...

    @property
    def knobs(self) -> Mapping[str, KnobValue]:
        """Knob values."""
        ...


#: Specs per vectorized chunk of :meth:`IrtModel.predict_many` (bounds temporary memory).
_BATCH_CHUNK = 64


@dataclass(frozen=True, slots=True)
class UnitPrediction:
    """Marginal success probability of one unit in a spec (rollout effect integrated)."""

    unit_id: str
    q_mean: float


@dataclass(slots=True)
class _Draws:
    """Per-draw task quantities of one spec."""

    p_pass: FloatArray
    reward_mean: FloatArray
    reward_sq: FloatArray
    unit_marginals: FloatArray


def _as_composition(name: str) -> CompositionName:
    if name == "fraction":
        return "fraction"
    if name == "opaque":
        return "opaque"
    if name != "all":
        raise StateError(f"unknown composition rule {name!r}")
    return "all"


def _new_rng_normal(seed: int, size: int, *scope: str) -> FloatArray:
    return make_rng(seed, *scope).standard_normal(size)


class _Snapshot:
    """Immutable copy of the parameter arrays used for predictions and posterior samples.

    Index maps are shared with the model: they only ever grow, and entries beyond the copied
    arrays are treated as unknown (prior).
    """

    def __init__(self, model: "IrtModel", copy: bool) -> None:
        def take(arr: FloatArray) -> FloatArray:
            return arr.copy() if copy else arr

        self.m = model
        self.theta, self.theta_var = take(model._theta.a), take(model._theta_var.a)
        self.b, self.b_var = take(model._b.a), take(model._b_var.a)
        self.c, self.c_var = take(model._c.a), take(model._c_var.a)
        self.rho, self.rho_var = take(model._rho.a), take(model._rho_var.a)
        self.w = take(model._w.a)
        self.k_raw, self.k_reg = take(model._k_raw.a), take(model._k_reg.a)
        self.lam_raw, self.g0 = take(model._lam_raw.a), take(model._g0.a)
        self.gv, self.gn = take(model._gv.a), take(model._gn.a)
        self.t_nobs = model._t_nobs.a.copy() if copy else model._t_nobs.a
        self.current = model._current
        self.flagged = frozenset(model._guard.flagged_groups)

    # --- parameter lookups (prior when unknown) ---
    def theta_of(self, version: str | None) -> tuple[float, float]:
        m = self.m
        idx = self.current if version is None else m._v_index.get(version, -1)
        if 0 <= idx < len(self.theta):
            return float(self.theta[idx]), float(self.theta_var[idx])
        return 0.0, m._pri.theta0_sd**2

    def repo_of(self, repo_id: str) -> tuple[float, float]:
        idx = self.m._r_index.get(repo_id, -1)
        if 0 <= idx < len(self.rho):
            return float(self.rho[idx]), float(self.rho_var[idx])
        return self.m._rho0, self.m._rho_sd**2

    def weight_of(self, family: str, name: str) -> float:
        m = self.m
        f = m._f_index.get(family, -1)
        idx = m._w_index.get((f, name), -1) if f >= 0 else -1
        if 0 <= idx < len(self.w):
            return float(self.w[idx])
        return m._prior_weight(family, name)

    def unit_of(self, unit_id: str, family: str, repo_id: str) -> tuple[float, float]:
        idx = self.m._u_index.get(unit_id, -1)
        if 0 <= idx < len(self.b):
            return float(self.b[idx]), float(self.b_var[idx])
        feats = encode_features(self.m._info.unit_features(unit_id))
        mean = sum(self.weight_of(family, k) * v for k, v in feats.items())
        rho_m, rho_v = self.repo_of(repo_id)
        return mean + rho_m, self.m._pri.b_sd**2 + rho_v

    def family_scalars(self, family: str) -> tuple[float, float, float, float]:
        """``(lambda, gamma0, softplus(gammav_raw), softplus(gamman_raw))``."""
        f = self.m._f_index.get(family, -1)
        if 0 <= f < len(self.lam_raw):
            lam_raw, g0, gv, gn = self.lam_raw[f], self.g0[f], self.gv[f], self.gn[f]
        else:
            fp = self.m._family_prior(family)
            lam_raw, g0 = fp.load_raw, fp.regression_intercept
            gv, gn = fp.regression_ability_raw, fp.regression_load_raw
        sp = softplus(np.array([lam_raw, gv, gn], dtype=np.float64))
        return float(sp[0]), float(g0), float(sp[1]), float(sp[2])

    def knob_terms(self, spec: SpecLike) -> tuple[float, float]:
        """Knob effect on the unit logit and on the regression logit."""
        m = self.m
        f = m._f_index.get(spec.family, -1)
        meta = m._meta(spec.family)
        effect = reg = 0.0
        for name, (value, direction) in encode_knobs(spec.knobs, meta).items():
            idx = m._k_index.get((f, name), -1) if f >= 0 else -1
            if 0 <= idx < len(self.k_raw):
                raw, sign, kreg = float(self.k_raw[idx]), int(m._k_sign.a[idx]), self.k_reg[idx]
            else:
                kp = m._knob_prior(spec.family, name, direction)
                raw, sign, kreg = kp.raw, _SIGN.get(direction, 0), kp.regression
            eff = sign * math.log1p(math.exp(raw)) if sign != 0 else raw
            effect += eff * value
            reg += float(kreg) * value
        return effect, reg

    def task_of(self, spec: SpecLike) -> tuple[float, float, bool]:
        idx = self.m._t_index.get(spec.variant_id, -1)
        if 0 <= idx < len(self.c) and self.t_nobs[idx] > 0:
            return float(self.c[idx]), float(self.c_var[idx]), True
        return 0.0, self.m._pri.task_sd**2, False

    # --- integration ---
    def draws(
        self,
        spec: SpecLike,
        version: str | None,
        z_theta: FloatArray,
        z_units: FloatArray,
        z_task: FloatArray,
    ) -> _Draws:
        """Task quantities for each draw ``s`` (shape ``S``).

        Args:
            spec: The variant spec.
            version: Policy version (``None`` = current).
            z_theta: Standard normals for theta (``S``).
            z_units: Standard normals per unit (``S x n``), columns in ``spec.unit_ids`` order.
            z_task: Standard normals for ``c_t`` (``S``); only used for observed tasks.
        """
        m = self.m
        comp = m._composition(spec.family)
        th_m, th_v = self.theta_of(version)
        theta = th_m + math.sqrt(th_v) * z_theta
        n = len(spec.unit_ids)
        ub = [self.unit_of(u, spec.family, spec.repo_id) for u in spec.unit_ids]
        b_mean = np.array([x[0] for x in ub], dtype=np.float64)
        b_sd = np.sqrt(np.array([x[1] for x in ub], dtype=np.float64))
        b = b_mean[None, :] + b_sd[None, :] * z_units
        c_m, c_v, observed = self.task_of(spec)
        if observed:
            c = c_m + math.sqrt(c_v) * z_task
            eta_var = m._pri.rollout_sd**2
        else:
            # An unobserved task's residual is shared by the whole rollout like eta, so it is
            # integrated exactly by widening the quadrature (keeps supersets monotone).
            c = np.zeros_like(theta)
            eta_var = m._pri.rollout_sd**2 + c_v
        lam, g0, gv, gn = self.family_scalars(spec.family)
        knob, knob_reg = self.knob_terms(spec)
        load = m._load(n)
        base = theta + c + knob - lam * load
        shift = math.sqrt(eta_var) * m._nodes
        weights = np.exp(m._log_weights)
        size = len(theta)
        if n == 0:
            ones = np.ones(size)
            return _Draws(ones, ones, ones, np.zeros(0))
        z = base[:, None, None] - b[:, None, :] + shift[None, :, None]
        log_p = -np.logaddexp(0.0, -z)
        p = np.exp(log_p)
        p_all = np.exp(log_p.sum(axis=2)) @ weights
        unit_marg = np.einsum("skn,k->sn", p, weights)
        if comp == "all":
            noreg = sigmoid(g0 + gv * theta - gn * load + knob_reg)
            p_pass = noreg * p_all
            return _Draws(p_pass, p_pass, p_pass, unit_marg.mean(axis=0))
        if comp == "opaque":
            return _Draws(p_all, p_all, p_all, unit_marg.mean(axis=0))
        mean_k = p.mean(axis=2)
        var_k = (p * (1.0 - p)).sum(axis=2) / (n * n)
        r_mean = mean_k @ weights
        r_sq = (mean_k * mean_k + var_k) @ weights
        return _Draws(p_all, r_mean, r_sq, unit_marg.mean(axis=0))

    def draws_many(
        self,
        specs: Sequence[SpecLike],
        version: str | None,
        z_theta: FloatArray,
        z_units: Sequence[FloatArray],
        z_task: FloatArray,
    ) -> list[_Draws]:
        """:meth:`draws` for many specs at once, vectorized over specs of equal family and size.

        Args:
            specs: The specs (variant specs or drafts).
            version: Policy version (``None`` = current), shared by all specs.
            z_theta: Standard normals for theta (``S``), shared by all specs.
            z_units: Per spec, standard normals per unit (``S x n``).
            z_task: Standard normals for ``c_t`` per spec (``B x S``).

        Returns:
            One :class:`_Draws` per spec, equal to :meth:`draws` up to floating-point rounding.
        """
        m = self.m
        th_m, th_v = self.theta_of(version)
        theta = th_m + math.sqrt(th_v) * z_theta
        size = len(theta)
        weights = np.exp(m._log_weights)
        out: list[_Draws | None] = [None] * len(specs)
        groups: dict[tuple[str, int], list[int]] = {}
        for i, spec in enumerate(specs):
            groups.setdefault((spec.family, len(spec.unit_ids)), []).append(i)
        units: dict[tuple[str, str, str], tuple[float, float]] = {}
        knobs: dict[tuple[str, str], tuple[float, float]] = {}
        rollout_var = m._pri.rollout_sd**2
        for (family, n), members in sorted(groups.items()):
            if n == 0:
                ones = np.ones(size)
                for i in members:
                    out[i] = _Draws(ones, ones, ones, np.zeros(0))
                continue
            comp = m._composition(family)
            lam, g0, gv, gn = self.family_scalars(family)
            load = m._load(n)
            for start in range(0, len(members), _BATCH_CHUNK):
                idx = members[start : start + _BATCH_CHUNK]
                rows = len(idx)
                b_mean = np.empty((rows, n))
                b_var = np.empty((rows, n))
                c = np.zeros((rows, size))
                eta_var = np.empty(rows)
                knob = np.empty(rows)
                knob_reg = np.empty(rows)
                for j, i in enumerate(idx):
                    spec = specs[i]
                    for k, unit_id in enumerate(spec.unit_ids):
                        ukey = (unit_id, family, spec.repo_id)
                        uval = units.get(ukey)
                        if uval is None:
                            uval = units[ukey] = self.unit_of(unit_id, family, spec.repo_id)
                        b_mean[j, k], b_var[j, k] = uval
                    c_m, c_v, observed = self.task_of(spec)
                    if observed:
                        c[j] = c_m + math.sqrt(c_v) * z_task[i]
                        eta_var[j] = rollout_var
                    else:
                        eta_var[j] = rollout_var + c_v
                    kkey = (family, repr(sorted(spec.knobs.items())))
                    kval = knobs.get(kkey)
                    if kval is None:
                        kval = knobs[kkey] = self.knob_terms(spec)
                    knob[j], knob_reg[j] = kval
                zu = np.stack([z_units[i] for i in idx])
                b = b_mean[:, None, :] + np.sqrt(b_var)[:, None, :] * zu
                base = theta[None, :] + c + knob[:, None] - lam * load
                shift = np.sqrt(eta_var)[:, None] * m._nodes[None, :]
                z = base[:, :, None, None] - b[:, :, None, :] + shift[:, None, :, None]
                log_p = -np.logaddexp(0.0, -z)
                p = np.exp(log_p)
                p_all = np.exp(log_p.sum(axis=3)) @ weights
                unit_marg = np.einsum("bskn,k->bsn", p, weights).mean(axis=1)
                if comp == "all":
                    noreg = sigmoid(g0 + gv * theta[None, :] - gn * load + knob_reg[:, None])
                    p_pass = noreg * p_all
                    for j, i in enumerate(idx):
                        out[i] = _Draws(p_pass[j], p_pass[j], p_pass[j], unit_marg[j])
                elif comp == "opaque":
                    for j, i in enumerate(idx):
                        out[i] = _Draws(p_all[j], p_all[j], p_all[j], unit_marg[j])
                else:
                    mean_k = p.mean(axis=3)
                    var_k = (p * (1.0 - p)).sum(axis=3) / (n * n)
                    r_mean = mean_k @ weights
                    r_sq = (mean_k * mean_k + var_k) @ weights
                    for j, i in enumerate(idx):
                        out[i] = _Draws(p_all[j], r_mean[j], r_sq[j], unit_marg[j])
        return [d for d in out if d is not None]


class IrtPosteriorSample:
    """One joint posterior draw (``docs/06`` §3, ``docs/07`` §3).

    Every parameter's standard normal is derived from ``(sample seed, parameter key)``, so the draw
    is shared by all candidates, consistent across calls and independent of query order.
    Parameters are a snapshot of the model at :meth:`IrtModel.sample` time; Beta fallback states
    are read when queried.
    """

    def __init__(self, model: "IrtModel", seed: int) -> None:
        """Create a draw (use :meth:`IrtModel.sample`)."""
        self._snap = _Snapshot(model, copy=True)
        self._model = model
        self.seed = seed
        self._z: dict[tuple[str, str], float] = {}

    def _normal(self, kind: str, key: str) -> float:
        cached = self._z.get((kind, key))
        if cached is None:
            cached = float(_new_rng_normal(self.seed, 1, "sample", kind, key)[0])
            self._z[(kind, key)] = cached
        return cached

    def pass_probability(self, spec: VariantSpec, policy_version: str) -> float:
        """Pass probability of ``spec`` for ``policy_version`` under this draw."""
        z_theta = np.array([self._normal("theta", policy_version)])
        z_units = np.array([[self._normal("unit", u) for u in spec.unit_ids]], dtype=np.float64)
        z_units = z_units.reshape(1, len(spec.unit_ids))
        z_task = np.array([self._normal("task", spec.variant_id)])
        p = float(self._snap.draws(spec, policy_version, z_theta, z_units, z_task).p_pass[0])
        return self._blend(spec, p, policy_version)

    def pass_probabilities(self, specs: Sequence[SpecLike], policy_version: str) -> FloatArray:
        """:meth:`pass_probability` of many specs (or drafts) at once, vectorized.

        Equal to calling :meth:`pass_probability` per spec up to floating-point rounding.
        """
        if not specs:
            return np.zeros(0)
        z_theta = np.array([self._normal("theta", policy_version)])
        z_units = [
            np.array([[self._normal("unit", u) for u in s.unit_ids]], dtype=np.float64).reshape(
                1, len(s.unit_ids)
            )
            for s in specs
        ]
        z_task = np.array([[self._normal("task", s.variant_id)] for s in specs])
        draws = self._snap.draws_many(specs, policy_version, z_theta, z_units, z_task)
        return np.array(
            [
                self._blend(spec, float(d.p_pass[0]), policy_version)
                for spec, d in zip(specs, draws, strict=True)
            ],
            dtype=np.float64,
        )

    def _blend(self, spec: SpecLike, p: float, policy_version: str) -> float:
        model = self._model
        if model._use_blend(spec, self._snap.flagged):
            ordinal = model._version_ordinal(policy_version)
            state = model._beta.get(spec.variant_id, ordinal)
            if state is not None:
                rng = make_rng(self.seed, "sample", "beta", spec.variant_id)
                draw = float(rng.beta(max(state.alpha, 1e-6), max(state.beta, 1e-6)))
                w = state.n_obs / (state.n_obs + BLEND_PSEUDO_ROLLOUTS)
                p = (1.0 - w) * p + w * draw
        return min(max(p, 0.0), 1.0)


@dataclass(slots=True)
class _Batch:
    """Usable rollouts of one ``observe`` call, in the store's layout."""

    version: IntArray
    task: IntArray
    reg: IntArray
    starts: IntArray
    unit: IntArray
    y: FloatArray


class IrtModel:
    """Unit-level IRT difficulty model implementing :class:`DifficultyModel` (``docs/06``)."""

    def __init__(
        self,
        config: DifficultyConfig | None = None,
        unit_info: UnitInfo | None = None,
        *,
        global_prior: GlobalPrior | None = None,
        seed: int = 0,
        predict_samples: int = PREDICT_SAMPLES,
        refit_max_iter: int = 200,
        auto_refit: bool = True,
        on_report: Callable[[FitReport], None] | None = None,
    ) -> None:
        """Create an empty model.

        Args:
            config: ``difficulty:`` settings (defaults if ``None``).
            unit_info: Unit features and family metadata (empty lookup if ``None``).
            global_prior: Workspace-global prior (``docs/06`` §5); population defaults if ``None``.
            seed: Seed of all derived random numbers (predictions are deterministic given it).
            predict_samples: Posterior draws per :meth:`predict` call.
            refit_max_iter: L-BFGS iteration cap of a refit.
            auto_refit: Refit every ``refit_every_unit_obs`` observations and on ``advance``.
            on_report: Called with the :class:`FitReport` of every online update that learned
                from at least one observation and of every refit (e.g. to publish
                ``model_updated`` events, ``docs/06`` §3). Exceptions propagate to the caller.
        """
        self.config = config or DifficultyConfig()
        if self.config.skill_groups:
            raise ConfigError(
                "difficulty.skill_groups (multi-skill ability offsets) is not implemented yet; "
                "leave it empty"
            )
        self._pri = self.config.priors
        self._info: UnitInfo = unit_info or StaticUnitInfo()
        self._global = global_prior
        self.seed = seed
        self.predict_samples = predict_samples
        self.refit_max_iter = refit_max_iter
        self.auto_refit = auto_refit
        self._nodes, self._log_weights = gauss_hermite(
            self.config.quadrature_nodes if self._pri.rollout_sd > 0 else 1
        )
        self._rho0 = global_prior.repo_offset_mean if global_prior else 0.0
        self._rho_sd = global_prior.repo_offset_sd if global_prior else self._pri.repo_sd
        self._z_cache: dict[tuple[str, str], FloatArray] = {}
        self._meta_cache: dict[str, FamilyMeta] = {}
        self.last_report: FitReport | None = None
        self.on_report = on_report
        self._reset()

    # ------------------------------------------------------------------ registries
    def _reset(self) -> None:
        # versions
        self._v_ids: list[str] = []
        self._v_index: dict[str, int] = {}
        self._v_parent, self._v_ordinal = GrowInt(), GrowInt()
        self._v_steps, self._v_pmean, self._v_psd = GrowFloat(), GrowFloat(), GrowFloat()
        self._theta, self._theta_var = GrowFloat(), GrowFloat()
        self._current = -1
        self._ordinal = 0
        # families
        self._f_ids: list[str] = []
        self._f_index: dict[str, int] = {}
        self._f_comp: list[CompositionName] = []
        self._lam_raw, self._g0, self._gv, self._gn = (
            GrowFloat(),
            GrowFloat(),
            GrowFloat(),
            GrowFloat(),
        )
        self._lam0, self._g00, self._gv0, self._gn0 = (
            GrowFloat(),
            GrowFloat(),
            GrowFloat(),
            GrowFloat(),
        )
        # unit features and knob features
        self._w_keys: list[tuple[int, str]] = []
        self._w_index: dict[tuple[int, str], int] = {}
        self._w, self._w0 = GrowFloat(), GrowFloat()
        self._k_keys: list[tuple[int, str]] = []
        self._k_index: dict[tuple[int, str], int] = {}
        self._k_sign = GrowInt()
        self._k_raw, self._k_raw0, self._k_reg = GrowFloat(), GrowFloat(), GrowFloat()
        # repos
        self._r_ids: list[str] = []
        self._r_index: dict[str, int] = {}
        self._rho, self._rho_var = GrowFloat(), GrowFloat()
        # units
        self._u_ids: list[str] = []
        self._u_index: dict[str, int] = {}
        self._u_repo, self._u_family = GrowInt(), GrowInt()
        self._b, self._b_var = GrowFloat(), GrowFloat()
        self._uf_unit, self._uf_feat, self._uf_val = GrowInt(), GrowInt(), GrowFloat()
        # tasks (keyed by variant ID)
        self._t_ids: list[str] = []
        self._t_index: dict[str, int] = {}
        self._t_family, self._t_repo, self._t_nobs = GrowInt(), GrowInt(), GrowInt()
        self._t_load, self._c, self._c_var = GrowFloat(), GrowFloat(), GrowFloat()
        self._tk_task, self._tk_knob, self._tk_val = GrowInt(), GrowInt(), GrowFloat()
        # observation store (rollouts deduplicated, observations contiguous per rollout)
        self._ro_version, self._ro_task, self._ro_reg = GrowInt(), GrowInt(), GrowInt()
        self._ro_start = GrowInt()
        self._ro_count = GrowFloat()
        self._ob_unit, self._ob_y = GrowInt(), GrowFloat()
        self._ro_key: dict[tuple[object, ...], int] = {}
        self._n_unit_obs = 0
        self._obs_since_refit = 0
        self._n_refits = 0
        # fallback and guard
        self._beta = BetaFallback(self.config.beta_fallback.discount)
        self._guard = MisfitGuard(self.config.max_ece)

    def _meta(self, family: str) -> FamilyMeta:
        meta = self._meta_cache.get(family)
        if meta is None:
            meta = self._info.family_meta(family) or FamilyMeta()
            self._meta_cache[family] = meta
        return meta

    def _composition(self, family: str) -> CompositionName:
        f = self._f_index.get(family, -1)
        return self._f_comp[f] if f >= 0 else self._meta(family).composition

    def _family_prior(self, family: str) -> FamilyPrior:
        if self._global is not None and family in self._global.families:
            return self._global.families[family]
        return FamilyPrior(
            load_raw=_LOAD_RAW_MEAN,
            regression_intercept=_REG_INTERCEPT_MEAN,
            regression_ability_raw=_REG_SLOPE_RAW_MEAN,
            regression_load_raw=_REG_SLOPE_RAW_MEAN,
        )

    def _prior_weight(self, family: str, name: str) -> float:
        return self._family_prior(family).feature_weights.get(name, 0.0)

    def _knob_prior(self, family: str, name: str, direction: KnobDirection) -> KnobPrior:
        fp = self._family_prior(family)
        if name in fp.knobs:
            return fp.knobs[name]
        raw = _KNOB_RAW_MEAN_SIGNED if _SIGN.get(direction, 0) != 0 else 0.0
        return KnobPrior(raw=raw, direction=direction)

    def _family(self, family: str) -> int:
        f = self._f_index.get(family)
        if f is not None:
            return f
        f = len(self._f_ids)
        self._f_ids.append(family)
        self._f_index[family] = f
        self._f_comp.append(self._meta(family).composition)
        fp = self._family_prior(family)
        for grow, grow0, val in (
            (self._lam_raw, self._lam0, fp.load_raw),
            (self._g0, self._g00, fp.regression_intercept),
            (self._gv, self._gv0, fp.regression_ability_raw),
            (self._gn, self._gn0, fp.regression_load_raw),
        ):
            grow.append(val)
            grow0.append(val)
        return f

    def _feature(self, f: int, name: str) -> int:
        key = (f, name)
        idx = self._w_index.get(key)
        if idx is None:
            idx = len(self._w_keys)
            self._w_keys.append(key)
            self._w_index[key] = idx
            w0 = self._prior_weight(self._f_ids[f], name)
            self._w.append(w0)
            self._w0.append(w0)
        return idx

    def _knob(self, f: int, name: str, direction: KnobDirection) -> int:
        key = (f, name)
        idx = self._k_index.get(key)
        if idx is None:
            idx = len(self._k_keys)
            self._k_keys.append(key)
            self._k_index[key] = idx
            kp = self._knob_prior(self._f_ids[f], name, direction)
            self._k_sign.append(_SIGN.get(direction, 0))
            self._k_raw.append(kp.raw)
            self._k_raw0.append(kp.raw)
            self._k_reg.append(kp.regression)
        return idx

    def _repo(self, repo_id: str) -> int:
        idx = self._r_index.get(repo_id)
        if idx is None:
            idx = len(self._r_ids)
            self._r_ids.append(repo_id)
            self._r_index[repo_id] = idx
            self._rho.append(self._rho0)
            self._rho_var.append(self._rho_sd**2)
        return idx

    def _unit(self, unit_id: str, f: int, r: int) -> int:
        idx = self._u_index.get(unit_id)
        if idx is not None:
            return idx
        idx = len(self._u_ids)
        self._u_ids.append(unit_id)
        self._u_index[unit_id] = idx
        self._u_repo.append(r)
        self._u_family.append(f)
        mean = float(self._rho.a[r])
        for name, value in encode_features(self._info.unit_features(unit_id)).items():
            feat = self._feature(f, name)
            self._uf_unit.append(idx)
            self._uf_feat.append(feat)
            self._uf_val.append(value)
            mean += float(self._w.a[feat]) * value
        self._b.append(mean)
        self._b_var.append(self._pri.b_sd**2 + float(self._rho_var.a[r]))
        return idx

    def _load(self, n: int) -> float:
        if n <= 0 or self.config.load_fn == "none":
            return 0.0
        return math.log(n) if self.config.load_fn == "log" else float(n - 1)

    def _task(self, spec: VariantSpec) -> int:
        idx = self._t_index.get(spec.variant_id)
        if idx is not None:
            return idx
        f = self._family(spec.family)
        r = self._repo(spec.repo_id)
        idx = len(self._t_ids)
        self._t_ids.append(spec.variant_id)
        self._t_index[spec.variant_id] = idx
        self._t_family.append(f)
        self._t_repo.append(r)
        self._t_nobs.append(0)
        self._t_load.append(self._load(len(spec.unit_ids)))
        self._c.append(0.0)
        self._c_var.append(self._pri.task_sd**2)
        for name, (value, direction) in encode_knobs(spec.knobs, self._meta(spec.family)).items():
            k = self._knob(f, name, direction)
            self._tk_task.append(idx)
            self._tk_knob.append(k)
            self._tk_val.append(value)
        for unit_id in spec.unit_ids:
            self._unit(unit_id, f, r)
        return idx

    def _add_version(
        self, version: str, parent: int, steps: float, prior_mean: float, prior_sd: float
    ) -> int:
        idx = len(self._v_ids)
        self._v_ids.append(version)
        self._v_index[version] = idx
        self._v_parent.append(parent)
        self._v_steps.append(steps)
        self._v_pmean.append(prior_mean)
        self._v_psd.append(prior_sd)
        self._v_ordinal.append(self._ordinal)
        if parent >= 0:
            step_var = self._pri.tau_per_1k_steps**2 * steps / 1000.0 + 1e-4
            self._theta.append(float(self._theta.a[parent]))
            self._theta_var.append(float(self._theta_var.a[parent]) + step_var)
        else:
            self._theta.append(prior_mean)
            self._theta_var.append(prior_sd**2)
        return idx

    def _version(self, version: str) -> int:
        idx = self._v_index.get(version)
        if idx is None:
            logger.warning(
                "policy version %r was never advanced; treating it as an unrelated chain", version
            )
            idx = self._add_version(version, -1, 0.0, 0.0, self._pri.theta0_sd)
            if self._current < 0:
                self._current = idx
        return idx

    def _version_ordinal(self, version: str | None) -> int:
        idx = self._current if version is None else self._v_index.get(version, -1)
        return int(self._v_ordinal.a[idx]) if idx >= 0 else self._ordinal

    def _group(self, spec: SpecLike) -> str:
        # Misfit guard groups [DEFAULT]: repo x family.
        return f"{spec.repo_id}/{spec.family}"

    def _use_blend(self, spec: SpecLike, flagged: frozenset[str] | set[str]) -> bool:
        return self._composition(spec.family) == "opaque" or self._group(spec) in flagged

    # ------------------------------------------------------------------ properties
    @property
    def current_version(self) -> str | None:
        """The latest advanced policy version, if any."""
        return self._v_ids[self._current] if self._current >= 0 else None

    @property
    def versions(self) -> list[str]:
        """Known policy versions in registration order."""
        return list(self._v_ids)

    @property
    def n_unit_observations(self) -> int:
        """Unit observations learned from so far."""
        return self._n_unit_obs

    def ability(self, policy_version: str | None = None) -> tuple[float, float]:
        """Posterior mean and standard deviation of theta for a version (prior if unknown)."""
        mean, var = _Snapshot(self, copy=False).theta_of(policy_version)
        return mean, math.sqrt(var)

    def unit_difficulty(self, unit_id: str) -> tuple[float, float] | None:
        """Posterior mean and standard deviation of ``b_u``, or ``None`` if never observed."""
        idx = self._u_index.get(unit_id)
        if idx is None:
            return None
        return float(self._b.a[idx]), math.sqrt(float(self._b_var.a[idx]))

    def miscalibrated_groups(self) -> list[str]:
        """Groups (``repo/family``) currently flagged by the misfit guard."""
        return self._guard.flagged_groups

    # ------------------------------------------------------------------ advance
    def advance(
        self,
        policy_version: str,
        train_steps: int,
        parent: str | None = None,
        *,
        new_chain: bool = False,
        prior_mean: float | None = None,
        prior_sd: float | None = None,
    ) -> None:
        """Declare a new policy version (``docs/06`` §2.3).

        Within a training run versions form a random-walk chain: the new version's theta prior
        is ``N(theta_parent, tau^2*Delta)`` with ``Delta = train_steps / 1000``. ``parent``
        defaults to the current version. ``new_chain=True`` (or no current version) starts an
        unrelated chain with prior ``N(prior_mean, prior_sd^2)``, by default the population
        prior ``N(0, theta0_sd^2)``; pass an offline calibration's estimate for a known model.

        Advancing to an existing version just makes it current. A refit runs if new observations
        arrived since the last one (``auto_refit``).
        """
        if train_steps < 0:
            raise ValueError("train_steps must be non-negative")
        if policy_version in self._v_index:
            self._current = self._v_index[policy_version]
            return
        self._ordinal += 1
        if new_chain or (parent is None and self._current < 0):
            idx = self._add_version(
                policy_version,
                -1,
                0.0,
                0.0 if prior_mean is None else prior_mean,
                self._pri.theta0_sd if prior_sd is None else prior_sd,
            )
        else:
            if parent is None:
                par = self._current
            elif parent in self._v_index:
                par = self._v_index[parent]
            else:
                raise NotFoundError(
                    f"parent policy version {parent!r} is unknown; advance it first"
                )
            idx = self._add_version(policy_version, par, float(train_steps), 0.0, 1.0)
        self._current = idx
        if self.auto_refit and self._obs_since_refit > 0:
            self.refit()

    # ------------------------------------------------------------------ observe
    def observe(self, results: Sequence[RolloutResult], specs: Mapping[str, VariantSpec]) -> None:
        """Online update from reported rollouts (``docs/06`` §3).

        Rollouts with ``infra_error`` are skipped (D-18); unit outcomes ``error`` are dropped.

        Raises:
            envloom.errors.NotFoundError: If a usable result's task has no spec in ``specs``.
        """
        start_time = time.perf_counter()
        usable = [r for r in results if r.usable_for_learning]
        skipped = len(results) - len(usable)
        if skipped:
            logger.debug("ignoring %d rollouts with infra_error", skipped)
        rows: list[tuple[int, int, int, list[tuple[int, float]]]] = []
        pairs: dict[tuple[str, str], list[float]] = {}
        spec_of: dict[tuple[str, str], VariantSpec] = {}
        for res in usable:
            spec = specs.get(res.task_id)
            if spec is None:
                raise NotFoundError(f"no variant spec for task {res.task_id}; pass it in specs")
            comp = self._composition(spec.family)
            t = self._task(spec)
            v = self._version(res.policy_version)
            obs = self._unit_obs(res, spec, comp)
            outcome = pass_outcome(res, spec, comp)
            if outcome is not None:
                key = (spec.variant_id, res.policy_version)
                pairs.setdefault(key, []).append(outcome)
                spec_of[key] = spec
            if not obs:
                continue
            reg = -1 if comp == "opaque" or not res.units else int(res.regressions > 0)
            rows.append((v, t, reg, obs))
        # Guard and Beta fallback use predictions made before this batch is learned from.
        self._record_task_outcomes(pairs, spec_of)
        if not rows:
            self.last_report = FitReport(kind="online", n_observations=0)
            return
        batch = self._append(rows)
        self._online_update(batch)
        n_obs = len(batch.unit)
        self._n_unit_obs += n_obs
        self._obs_since_refit += n_obs
        self._publish(
            FitReport(
                kind="online",
                n_observations=n_obs,
                metrics={"rollouts": float(len(rows)), "skipped_infra_error": float(skipped)},
                duration_s=time.perf_counter() - start_time,
            )
        )
        if self.auto_refit and self._obs_since_refit >= self.config.refit_every_unit_obs:
            self.refit()

    def _unit_obs(
        self, res: RolloutResult, spec: VariantSpec, comp: str
    ) -> list[tuple[int, float]]:
        if comp == "opaque":
            if len(spec.unit_ids) != 1:
                logger.warning(
                    "opaque spec %s has %d units; skipped", spec.variant_id, len(spec.unit_ids)
                )
                return []
            unit = self._u_index[spec.unit_ids[0]]
            if res.units:
                out = res.units[0].outcome
                return [] if out == "error" else [(unit, 1.0 if out == "solved" else 0.0)]
            if res.reward is None:
                return []
            return [(unit, min(max(float(res.reward), 0.0), 1.0))]
        in_spec = set(spec.unit_ids)
        obs: dict[int, float] = {}
        for ru in res.units:
            if ru.outcome == "error" or ru.unit_id not in in_spec:
                continue
            obs[self._u_index[ru.unit_id]] = 1.0 if ru.outcome == "solved" else 0.0
        return sorted(obs.items())

    def _record_task_outcomes(
        self,
        pairs: Mapping[tuple[str, str], list[float]],
        spec_of: Mapping[tuple[str, str], VariantSpec],
    ) -> None:
        guard_pairs: dict[str, list[tuple[float, float]]] = {}
        for key in sorted(pairs):
            spec, outcomes = spec_of[key], pairs[key]
            draws = self._mc_draws(spec, key[1])
            p_mean = float(draws.p_pass.mean())
            p_var = float(draws.p_pass.var())
            guard_pairs.setdefault(self._group(spec), []).extend((p_mean, y) for y in outcomes)
            succ = float(sum(outcomes))
            self._beta.update(
                spec.variant_id,
                succ,
                float(len(outcomes)) - succ,
                self._version_ordinal(key[1]),
                init=(p_mean, max(p_var, 1e-6)),
                n_obs=len(outcomes),
            )
        for group in sorted(guard_pairs):
            self._guard.record(group, guard_pairs[group])

    def _append(self, rows: list[tuple[int, int, int, list[tuple[int, float]]]]) -> _Batch:
        """Add rollouts to the store (deduplicated) and return them as a batch."""
        b_version: list[int] = []
        b_task: list[int] = []
        b_reg: list[int] = []
        b_starts: list[int] = []
        b_unit: list[int] = []
        b_y: list[float] = []
        for v, t, reg, obs in rows:
            b_version.append(v)
            b_task.append(t)
            b_reg.append(reg)
            b_starts.append(len(b_unit))
            for u, y in obs:
                b_unit.append(u)
                b_y.append(y)
            self._t_nobs.a[t] += 1
            key = (v, t, reg, tuple(obs))
            idx = self._ro_key.get(key)
            if idx is not None:
                self._ro_count.a[idx] += 1.0
                continue
            self._ro_key[key] = len(self._ro_version)
            self._ro_version.append(v)
            self._ro_task.append(t)
            self._ro_reg.append(reg)
            self._ro_count.append(1.0)
            self._ro_start.append(len(self._ob_unit))
            self._ob_unit.extend(np.array([u for u, _ in obs], dtype=np.int64))
            self._ob_y.extend(np.array([y for _, y in obs], dtype=np.float64))
        return _Batch(
            version=np.array(b_version, dtype=np.int64),
            task=np.array(b_task, dtype=np.int64),
            reg=np.array(b_reg, dtype=np.int64),
            starts=np.array(b_starts, dtype=np.int64),
            unit=np.array(b_unit, dtype=np.int64),
            y=np.array(b_y, dtype=np.float64),
        )

    # ------------------------------------------------------------------ online update
    def _task_shift(self, tasks: IntArray) -> FloatArray:
        """``c_t + knob effects - lambda g(n)`` for the given task indices."""
        n_t = len(self._t_ids)
        k_sign = self._k_sign.a
        raw = self._k_raw.a
        eff = np.where(k_sign != 0, k_sign * softplus(raw), raw)
        kn = np.bincount(
            self._tk_task.a, weights=eff[self._tk_knob.a] * self._tk_val.a, minlength=n_t
        )
        lam = softplus(self._lam_raw.a)
        shift = self._c.a + kn - lam[self._t_family.a] * self._t_load.a
        return shift[tasks]

    def _regression_terms(self, batch: _Batch) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Regression-logit derivatives w.r.t. theta per batch rollout (gradient, Hessian, mask)."""
        mask = (batch.reg >= 0).astype(np.float64)
        if not mask.any():
            zeros = np.zeros(len(batch.task))
            return zeros, zeros, mask
        n_t = len(self._t_ids)
        regk = np.bincount(
            self._tk_task.a, weights=self._k_reg.a[self._tk_knob.a] * self._tk_val.a, minlength=n_t
        )
        fam = self._t_family.a[batch.task]
        spv = softplus(self._gv.a)[fam]
        s = (
            self._g0.a[fam]
            + spv * self._theta.a[batch.version]
            - softplus(self._gn.a)[fam] * self._t_load.a[batch.task]
            + regk[batch.task]
        )
        sg = sigmoid(s)
        reg = np.clip(batch.reg, 0, 1).astype(np.float64)
        grad = mask * ((1.0 - reg) - sg) * spv
        hess = -mask * sg * (1.0 - sg) * spv * spv
        return grad, hess, mask

    def _batch_terms(self, batch: _Batch) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        shift = self._task_shift(batch.task) + self._theta.a[batch.version]
        rid = np.repeat(
            np.arange(len(batch.starts)), np.diff(np.append(batch.starts, len(batch.unit)))
        )
        z = shift[rid] - self._b.a[batch.unit]
        t = rollout_terms(
            z,
            batch.y,
            batch.starts,
            self._nodes,
            self._log_weights,
            self._pri.rollout_sd,
            hessian=True,
        )
        assert t.hess_obs is not None and t.hess_rollout is not None  # requested above
        return t.grad_obs, t.hess_obs, t.grad_rollout, t.hess_rollout

    @staticmethod
    def _newton(
        mean: FloatArray,
        prior_mean: FloatArray,
        prior_var: FloatArray,
        grad: FloatArray,
        hess: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """One damped Newton step on a diagonal Gaussian prior x likelihood; returns mean, var."""
        g = -(mean - prior_mean) / prior_var + grad
        h = np.minimum(-1.0 / prior_var + hess, -1e-9)
        step = np.clip(-g / h, -_MAX_NEWTON_STEP, _MAX_NEWTON_STEP)
        return mean + step, -1.0 / h

    def _online_update(self, batch: _Batch) -> None:
        """Theta (1-D Newton per version), then ADF updates of touched ``b_u`` and ``c_t``."""
        # theta_v for each version in the batch
        vers = np.unique(batch.version)
        prior_m, prior_v = self._theta.a[vers].copy(), self._theta_var.a[vers].copy()
        new_var = prior_v
        for _ in range(_ONLINE_NEWTON_STEPS):
            _, _, g_r, h_r = self._batch_terms(batch)
            rg, rh, _ = self._regression_terms(batch)
            n_v = len(self._v_ids)
            grad = np.bincount(batch.version, weights=g_r + rg, minlength=n_v)[vers]
            hess = np.bincount(batch.version, weights=h_r + rh, minlength=n_v)[vers]
            mean, new_var = self._newton(self._theta.a[vers], prior_m, prior_v, grad, hess)
            self._theta.a[vers] = mean
        self._theta_var.a[vers] = new_var
        # b_u for touched units (z depends on -b_u)
        units = np.unique(batch.unit)
        prior_m, prior_v = self._b.a[units].copy(), self._b_var.a[units].copy()
        new_var = prior_v
        n_u = len(self._u_ids)
        for _ in range(_ONLINE_NEWTON_STEPS):
            g_i, h_i, _, _ = self._batch_terms(batch)
            grad = -np.bincount(batch.unit, weights=g_i, minlength=n_u)[units]
            hess = np.bincount(batch.unit, weights=h_i, minlength=n_u)[units]
            mean, new_var = self._newton(self._b.a[units], prior_m, prior_v, grad, hess)
            self._b.a[units] = mean
        self._b_var.a[units] = new_var
        # c_t for touched tasks
        if self._pri.task_sd > 0:
            tasks = np.unique(batch.task)
            prior_m, prior_v = self._c.a[tasks].copy(), self._c_var.a[tasks].copy()
            new_var = prior_v
            n_t = len(self._t_ids)
            for _ in range(_ONLINE_NEWTON_STEPS):
                _, _, g_r, h_r = self._batch_terms(batch)
                grad = np.bincount(batch.task, weights=g_r, minlength=n_t)[tasks]
                hess = np.bincount(batch.task, weights=h_r, minlength=n_t)[tasks]
                mean, new_var = self._newton(self._c.a[tasks], prior_m, prior_v, grad, hess)
                self._c.a[tasks] = mean
            self._c_var.a[tasks] = new_var

    # ------------------------------------------------------------------ refit
    def _refit_data(self) -> RefitData:
        return RefitData(
            ro_version=self._ro_version.a,
            ro_task=self._ro_task.a,
            ro_count=self._ro_count.a,
            ro_reg=self._ro_reg.a,
            starts=self._ro_start.a,
            ob_unit=self._ob_unit.a,
            ob_y=self._ob_y.a,
            t_family=self._t_family.a,
            t_load=self._t_load.a,
            tk_task=self._tk_task.a,
            tk_knob=self._tk_knob.a,
            tk_val=self._tk_val.a,
            u_repo=self._u_repo.a,
            uf_unit=self._uf_unit.a,
            uf_feat=self._uf_feat.a,
            uf_val=self._uf_val.a,
            v_parent=self._v_parent.a,
            v_steps=self._v_steps.a,
            v_pmean=self._v_pmean.a,
            v_psd=self._v_psd.a,
            k_sign=self._k_sign.a,
            k_raw0=self._k_raw0.a,
            w0=self._w0.a,
            lam0=self._lam0.a,
            g00=self._g00.a,
            gv0=self._gv0.a,
            gn0=self._gn0.a,
            rho0=self._rho0,
            rho_sd=self._rho_sd,
            b_sd=self._pri.b_sd,
            c_sd=self._pri.task_sd,
            eta_sd=self._pri.rollout_sd,
            tau_per_1k=self._pri.tau_per_1k_steps,
            nodes=self._nodes,
            log_weights=self._log_weights,
        )

    def refit(self) -> FitReport:
        """Full MAP refit with L-BFGS and diagonal Laplace variances, warm-started (``docs/06`` §3).

        Resets the misfit guard's rolling windows (calibration is re-established on new data).
        """
        start_time = time.perf_counter()
        if len(self._ro_version) == 0:
            return FitReport(kind="refit", n_observations=0)
        start = RefitParams(
            theta=self._theta.a.copy(),
            b=self._b.a.copy(),
            c=self._c.a.copy(),
            rho=self._rho.a.copy(),
            w=self._w.a.copy(),
            k_raw=self._k_raw.a.copy(),
            k_reg=self._k_reg.a.copy(),
            lam_raw=self._lam_raw.a.copy(),
            g0=self._g0.a.copy(),
            gv=self._gv.a.copy(),
            gn=self._gn.a.copy(),
        )
        result = run_refit(self._refit_data(), start, self.refit_max_iter)
        p = result.params
        self._theta.a[:] = p.theta
        self._theta_var.a[:] = result.theta_var
        self._b.a[:] = p.b
        self._b_var.a[:] = result.b_var
        self._c.a[:] = p.c
        if self._pri.task_sd > 0:
            self._c_var.a[:] = result.c_var
        self._rho.a[:] = p.rho
        self._rho_var.a[:] = result.rho_var
        self._w.a[:] = p.w
        self._k_raw.a[:] = p.k_raw
        self._k_reg.a[:] = p.k_reg
        self._lam_raw.a[:] = p.lam_raw
        self._g0.a[:] = p.g0
        self._gv.a[:] = p.gv
        self._gn.a[:] = p.gn
        self._obs_since_refit = 0
        self._n_refits += 1
        self._guard.reset()
        total = float(self._ro_count.a @ np.diff(np.append(self._ro_start.a, len(self._ob_unit))))
        report = FitReport(
            kind="refit",
            n_observations=self._n_unit_obs,
            metrics={
                "nll_before_per_obs": result.nll_before / max(total, 1.0),
                "nll_after_per_obs": result.nll_after / max(total, 1.0),
                "iterations": float(result.iterations),
                "converged": 1.0 if result.converged else 0.0,
                "stored_rollouts": float(len(self._ro_version)),
            },
            duration_s=time.perf_counter() - start_time,
        )
        logger.info(
            "difficulty refit: %d unit obs, nll/obs %.4f -> %.4f, %d iterations, %.2fs",
            self._n_unit_obs,
            report.metrics["nll_before_per_obs"],
            report.metrics["nll_after_per_obs"],
            result.iterations,
            report.duration_s,
        )
        self._publish(report)
        return report

    def _publish(self, report: FitReport) -> None:
        self.last_report = report
        if self.on_report is not None:
            self.on_report(report)

    # ------------------------------------------------------------------ predict / sample
    def _z(self, kind: str, key: str) -> FloatArray:
        cached = self._z_cache.get((kind, key))
        if cached is None:
            if len(self._z_cache) > 200_000:
                self._z_cache.clear()
            cached = _new_rng_normal(self.seed, self.predict_samples, "predict", kind, key)
            self._z_cache[(kind, key)] = cached
        return cached

    def _mc_draws(
        self, spec: VariantSpec, version: str | None, snap: _Snapshot | None = None
    ) -> _Draws:
        """Draws with common random numbers: theta per version, ``b_u`` per unit, one task stream.

        Sharing the standard normals across specs keeps predictions deterministic and makes a
        superset's prediction never exceed its subset's (``docs/06`` §4) draw by draw.
        """
        snap = snap or _Snapshot(self, copy=False)
        ver_key = version if version is not None else (self.current_version or "")
        z_theta = self._z("theta", ver_key)
        if spec.unit_ids:
            z_units = np.stack([self._z("unit", u) for u in spec.unit_ids], axis=1)
        else:
            z_units = np.zeros((self.predict_samples, 0))
        return snap.draws(spec, version, z_theta, z_units, self._z("task", ""))

    def predict(self, spec: VariantSpec, policy_version: str | None = None) -> Prediction:
        """Posterior predictive for ``spec`` (current version if ``None``; prior if unknown).

        ``p_mean`` is the probability of full success (every unit solved, plus no regressions
        for rule ``all``); ``reward_mean``/``reward_var`` follow the family's composition rule.
        Opaque tasks and miscalibrated groups blend in the Beta fallback (``source="blend"``).
        """
        draws = self._mc_draws(spec, policy_version)
        lo, hi = (float(q) for q in np.quantile(draws.p_pass, [0.05, 0.95]))
        return self._prediction(
            spec, draws, lo, hi, policy_version, set(self._guard.flagged_groups)
        )

    def predict_many(
        self, specs: Sequence[SpecLike], policy_version: str | None = None
    ) -> list[Prediction]:
        """:meth:`predict` for many specs (or drafts) at once, vectorized over the specs.

        Equal to calling :meth:`predict` per spec up to floating-point rounding; used by the
        teacher to score ``candidates_per_slot x n`` candidates per proposal (``docs/07`` §3).
        """
        if not specs:
            return []
        snap = _Snapshot(self, copy=False)
        ver_key = policy_version if policy_version is not None else (self.current_version or "")
        z_theta = self._z("theta", ver_key)
        size = self.predict_samples
        z_units = [
            np.stack([self._z("unit", u) for u in s.unit_ids], axis=1)
            if s.unit_ids
            else np.zeros((size, 0))
            for s in specs
        ]
        z_task = np.broadcast_to(self._z("task", ""), (len(specs), size))
        draws = snap.draws_many(specs, policy_version, z_theta, z_units, z_task)
        quantiles = np.quantile(np.stack([d.p_pass for d in draws]), [0.05, 0.95], axis=1)
        flagged = set(self._guard.flagged_groups)
        return [
            self._prediction(
                spec, d, float(quantiles[0, i]), float(quantiles[1, i]), policy_version, flagged
            )
            for i, (spec, d) in enumerate(zip(specs, draws, strict=True))
        ]

    def _prediction(
        self,
        spec: SpecLike,
        draws: _Draws,
        lo: float,
        hi: float,
        policy_version: str | None,
        flagged: set[str],
    ) -> Prediction:
        p_mean = float(draws.p_pass.mean())
        comp = self._composition(spec.family)
        if comp == "fraction":
            r_mean = float(draws.reward_mean.mean())
            r_var = max(float(draws.reward_sq.mean()) - r_mean * r_mean, 0.0)
        else:
            r_mean, r_var = p_mean, p_mean * (1.0 - p_mean)
        t_idx = self._t_index.get(spec.variant_id)
        n_obs = int(self._t_nobs.a[t_idx]) if t_idx is not None else 0
        source = "irt_v1"
        if self._use_blend(spec, flagged):
            state = self._beta.get(spec.variant_id, self._version_ordinal(policy_version))
            if state is not None and state.n_obs > 0:
                w = state.n_obs / (state.n_obs + BLEND_PSEUDO_ROLLOUTS)
                a, b = max(state.alpha, 1e-6), max(state.beta, 1e-6)
                b_lo, b_hi = (float(q) for q in beta_dist.ppf([0.05, 0.95], a, b))
                blended = (1.0 - w) * p_mean + w * state.mean
                lo, hi = min(lo, b_lo), max(hi, b_hi)
                if comp != "fraction":
                    r_mean, r_var = blended, blended * (1.0 - blended)
                p_mean = blended
                source = "blend"
        p_mean = min(max(p_mean, 0.0), 1.0)
        lo, hi = max(min(lo, p_mean), 0.0), min(max(hi, p_mean), 1.0)
        return Prediction(
            p_mean=p_mean,
            p_ci90=(lo, hi),
            reward_mean=r_mean,
            reward_var=r_var,
            n_obs=n_obs,
            source=source,
        )

    def predict_units(
        self, spec: VariantSpec, policy_version: str | None = None
    ) -> list[UnitPrediction]:
        """Marginal success probability of each unit of ``spec`` (rollout effect integrated)."""
        draws = self._mc_draws(spec, policy_version)
        return [
            UnitPrediction(unit_id=u, q_mean=float(q))
            for u, q in zip(spec.unit_ids, draws.unit_marginals, strict=True)
        ]

    def sample(self, rng: np.random.Generator) -> IrtPosteriorSample:
        """One joint posterior draw shared by all candidates (Thompson sampling)."""
        return IrtPosteriorSample(self, int(rng.integers(0, 2**63 - 1)))

    # ------------------------------------------------------------------ global prior
    def export_global_prior(self) -> GlobalPrior:
        """Workspace-global prior from the current fit (``docs/06`` §5, E-04).

        Contains per-family population parameters and the repo-offset *distribution* only — no
        per-repo or per-unit values.
        """
        families: dict[str, FamilyPrior] = {}
        n_units_f = np.bincount(self._u_family.a, minlength=len(self._f_ids))
        for f, name in enumerate(self._f_ids):
            weights = {
                feat: float(self._w.a[i]) for i, (ff, feat) in enumerate(self._w_keys) if ff == f
            }
            knobs = {
                kname: KnobPrior(
                    raw=float(self._k_raw.a[i]),
                    direction={-1: "harder_up", 1: "harder_down"}.get(
                        int(self._k_sign.a[i]), "unknown"
                    ),
                    regression=float(self._k_reg.a[i]),
                )
                for i, (ff, kname) in enumerate(self._k_keys)
                if ff == f
            }
            families[name] = FamilyPrior(
                feature_weights=dict(sorted(weights.items())),
                knobs=dict(sorted(knobs.items())),
                load_raw=float(self._lam_raw.a[f]),
                regression_intercept=float(self._g0.a[f]),
                regression_ability_raw=float(self._gv.a[f]),
                regression_load_raw=float(self._gn.a[f]),
                n_units=int(n_units_f[f]),
            )
        n_repos = len(self._r_ids)
        if n_repos >= 3:
            rho = self._rho.a
            sd = math.sqrt(float(rho.var()) + float(self._rho_var.a.mean()))
            mean, sd = float(rho.mean()), max(sd, 0.1)
        else:
            mean, sd = self._rho0, self._rho_sd
        return GlobalPrior(
            families=dict(sorted(families.items())),
            repo_offset_mean=mean,
            repo_offset_sd=sd,
            n_repos=n_repos,
        )

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state; floats are stored bit-exactly (base64 little-endian)."""
        arrays = {name: encode_array(grow.a) for name, grow in sorted(self._grows().items())}
        return {
            "format": _STATE_FORMAT,
            "versions": list(self._v_ids),
            "families": list(self._f_ids),
            "compositions": list(self._f_comp),
            "features": [[f, n] for f, n in self._w_keys],
            "knobs": [[f, n] for f, n in self._k_keys],
            "repos": list(self._r_ids),
            "units": list(self._u_ids),
            "tasks": list(self._t_ids),
            "arrays": dict(arrays),
            "current": self._current,
            "ordinal": self._ordinal,
            "n_unit_obs": self._n_unit_obs,
            "obs_since_refit": self._obs_since_refit,
            "n_refits": self._n_refits,
            "beta": self._beta.state_dict(),
            "guard": self._guard.state_dict(),
        }

    def _grows(self) -> dict[str, GrowFloat | GrowInt]:
        return {
            "v_parent": self._v_parent, "v_ordinal": self._v_ordinal, "v_steps": self._v_steps,
            "v_pmean": self._v_pmean, "v_psd": self._v_psd, "theta": self._theta,
            "theta_var": self._theta_var, "lam_raw": self._lam_raw, "g0": self._g0,
            "gv": self._gv, "gn": self._gn, "lam0": self._lam0, "g00": self._g00,
            "gv0": self._gv0, "gn0": self._gn0, "w": self._w, "w0": self._w0,
            "k_sign": self._k_sign, "k_raw": self._k_raw, "k_raw0": self._k_raw0,
            "k_reg": self._k_reg, "rho": self._rho, "rho_var": self._rho_var,
            "u_repo": self._u_repo, "u_family": self._u_family, "b": self._b,
            "b_var": self._b_var, "uf_unit": self._uf_unit, "uf_feat": self._uf_feat,
            "uf_val": self._uf_val, "t_family": self._t_family, "t_repo": self._t_repo,
            "t_nobs": self._t_nobs, "t_load": self._t_load, "c": self._c, "c_var": self._c_var,
            "tk_task": self._tk_task, "tk_knob": self._tk_knob, "tk_val": self._tk_val,
            "ro_version": self._ro_version, "ro_task": self._ro_task, "ro_reg": self._ro_reg,
            "ro_start": self._ro_start, "ro_count": self._ro_count, "ob_unit": self._ob_unit,
            "ob_y": self._ob_y,
        }  # fmt: skip

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore :meth:`state_dict` output (replaces all learned state)."""
        if get_str(state, "format") != _STATE_FORMAT:
            raise StateError(f"unsupported difficulty state format {state.get('format')!r}")
        self._reset()
        arrays = get_dict(state, "arrays")
        for name, grow in self._grows().items():
            data = decode_array(arrays[name]) if name in arrays else None
            if data is None:
                raise StateError(f"state is missing array {name!r}")
            if isinstance(grow, GrowInt):
                grow.extend(data.astype(np.int64))
            else:
                grow.extend(data.astype(np.float64))

        def strs(key: str) -> list[str]:
            return [str(x) for x in get_list(state, key)]

        def pairs(key: str) -> list[tuple[int, str]]:
            out = []
            for item in get_list(state, key):
                if not isinstance(item, list) or len(item) != 2:
                    raise StateError(f"state[{key!r}] entries must be [family_index, name]")
                out.append((int(str(item[0])), str(item[1])))
            return out

        self._v_ids = strs("versions")
        self._f_ids = strs("families")
        comps = strs("compositions")
        self._f_comp = [_as_composition(c) for c in comps]
        self._w_keys, self._k_keys = pairs("features"), pairs("knobs")
        self._r_ids, self._u_ids, self._t_ids = strs("repos"), strs("units"), strs("tasks")
        self._v_index = {v: i for i, v in enumerate(self._v_ids)}
        self._f_index = {v: i for i, v in enumerate(self._f_ids)}
        self._w_index = {k: i for i, k in enumerate(self._w_keys)}
        self._k_index = {k: i for i, k in enumerate(self._k_keys)}
        self._r_index = {v: i for i, v in enumerate(self._r_ids)}
        self._u_index = {v: i for i, v in enumerate(self._u_ids)}
        self._t_index = {v: i for i, v in enumerate(self._t_ids)}
        self._current = get_int(state, "current")
        self._ordinal = get_int(state, "ordinal")
        self._n_unit_obs = get_int(state, "n_unit_obs")
        self._obs_since_refit = get_int(state, "obs_since_refit")
        self._n_refits = get_int(state, "n_refits")
        # Rebuild the deduplication index from the store.
        starts = self._ro_start.a
        ends = np.append(starts[1:], len(self._ob_unit))
        units, ys = self._ob_unit.a, self._ob_y.a
        for i in range(len(starts)):
            obs = tuple(
                (int(u), float(y))
                for u, y in zip(units[starts[i] : ends[i]], ys[starts[i] : ends[i]], strict=True)
            )
            key = (int(self._ro_version.a[i]), int(self._ro_task.a[i]), int(self._ro_reg.a[i]), obs)
            self._ro_key[key] = i
        self._beta.load_state_dict(get_dict(state, "beta"))
        self._guard.load_state_dict(get_dict(state, "guard"))
