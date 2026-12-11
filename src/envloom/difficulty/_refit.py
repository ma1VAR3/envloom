"""Full MAP refit of the IRT model with L-BFGS and a diagonal Laplace covariance (``docs/06`` §3).

The negative log posterior is evaluated on the sparse observation store: per-rollout terms use
:func:`envloom.difficulty._likelihood.rollout_terms` and every scatter is a ``bincount``, so one
evaluation is linear in the number of unit observations times the quadrature nodes.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from envloom.difficulty._arrays import FloatArray, IntArray, sigmoid, softplus
from envloom.difficulty._likelihood import rollout_terms

__all__ = ["RefitData", "RefitParams", "RefitResult", "run_refit"]

#: Floor of the random-walk variance between versions, so ``train_steps = 0`` stays well posed.
THETA_STEP_FLOOR_VAR = 1e-4

# Weak Gaussian priors on population-level parameters [DEFAULT] (docs/06 §2.3 "weak").
W_SD = 1.0
KNOB_RAW_SD = 1.0
LOAD_RAW_SD = 1.0
REG_INTERCEPT_SD = 2.0
REG_SLOPE_RAW_SD = 1.0
REG_KNOB_SD = 1.0


@dataclass(slots=True)
class RefitParams:
    """All MAP parameters (raw, unconstrained scale)."""

    theta: FloatArray
    b: FloatArray
    c: FloatArray
    rho: FloatArray
    w: FloatArray
    k_raw: FloatArray
    k_reg: FloatArray
    lam_raw: FloatArray
    g0: FloatArray
    gv: FloatArray
    gn: FloatArray

    def sizes(self) -> list[int]:
        """Lengths in packing order."""
        return [len(getattr(self, name)) for name in _ORDER]

    def pack(self, fit_c: bool) -> FloatArray:
        """Concatenate into one vector (``c`` omitted when it is fixed at 0)."""
        parts = [getattr(self, n) for n in _ORDER if fit_c or n != "c"]
        return np.concatenate(parts).astype(np.float64)

    def unpack(self, x: FloatArray, fit_c: bool) -> "RefitParams":
        """Inverse of :meth:`pack` (``c`` stays zero when not fitted)."""
        values: dict[str, FloatArray] = {}
        pos = 0
        for name in _ORDER:
            n = len(getattr(self, name))
            if name == "c" and not fit_c:
                values[name] = np.zeros(n)
                continue
            values[name] = x[pos : pos + n]
            pos += n
        return RefitParams(**values)


_ORDER = ("theta", "b", "c", "rho", "w", "k_raw", "k_reg", "lam_raw", "g0", "gv", "gn")


@dataclass(slots=True)
class RefitData:
    """Observations, structure and prior settings of a refit."""

    # observation store
    ro_version: IntArray
    ro_task: IntArray
    ro_count: FloatArray
    ro_reg: IntArray
    starts: IntArray
    ob_unit: IntArray
    ob_y: FloatArray
    # tasks
    t_family: IntArray
    t_load: FloatArray
    tk_task: IntArray
    tk_knob: IntArray
    tk_val: FloatArray
    # units
    u_repo: IntArray
    uf_unit: IntArray
    uf_feat: IntArray
    uf_val: FloatArray
    # versions
    v_parent: IntArray
    v_steps: FloatArray
    v_pmean: FloatArray
    v_psd: FloatArray
    # prior means and signs
    k_sign: IntArray
    k_raw0: FloatArray
    w0: FloatArray
    lam0: FloatArray
    g00: FloatArray
    gv0: FloatArray
    gn0: FloatArray
    rho0: float
    rho_sd: float
    b_sd: float
    c_sd: float
    eta_sd: float
    tau_per_1k: float
    nodes: FloatArray
    log_weights: FloatArray
    rid: IntArray = field(init=False)

    def __post_init__(self) -> None:
        """Derive the observation → rollout map."""
        lens = np.diff(np.append(self.starts, len(self.ob_unit)))
        self.rid = np.repeat(np.arange(len(self.starts)), lens)

    def step_var(self) -> FloatArray:
        """Random-walk variance of each non-root version relative to its parent."""
        return self.tau_per_1k**2 * self.v_steps / 1000.0 + THETA_STEP_FLOOR_VAR


@dataclass(slots=True)
class RefitResult:
    """Fitted parameters, diagonal Laplace variances and diagnostics."""

    params: RefitParams
    theta_var: FloatArray
    b_var: FloatArray
    c_var: FloatArray
    rho_var: FloatArray
    nll_before: float
    nll_after: float
    iterations: int
    converged: bool


def _knob_effect(k_raw: FloatArray, k_sign: IntArray) -> tuple[FloatArray, FloatArray]:
    """Signed knob effect and its derivative w.r.t. the raw parameter."""
    signed = k_sign != 0
    eff = np.where(signed, k_sign * softplus(k_raw), k_raw)
    deriv = np.where(signed, k_sign * sigmoid(k_raw), 1.0)
    return eff, deriv


class _Objective:
    """Negative log posterior and gradient."""

    def __init__(self, data: RefitData, template: RefitParams, fit_c: bool) -> None:
        self.d = data
        self.template = template
        self.fit_c = fit_c
        self.n_t = len(data.t_family)
        self.n_k = len(data.k_sign)
        self.reg_mask = data.ro_reg >= 0

    def task_shift(
        self, p: RefitParams
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """Per-task ``c + knobs - load`` and pieces needed for gradients."""
        d = self.d
        eff, deff = _knob_effect(p.k_raw, d.k_sign)
        kn = np.bincount(d.tk_task, weights=eff[d.tk_knob] * d.tk_val, minlength=self.n_t)
        lam = softplus(p.lam_raw)
        shift = p.c + kn - lam[d.t_family] * d.t_load
        regk = np.bincount(d.tk_task, weights=p.k_reg[d.tk_knob] * d.tk_val, minlength=self.n_t)
        return shift, eff, deff, lam, regk

    def __call__(self, x: FloatArray) -> tuple[float, FloatArray]:
        d = self.d
        p = self.template.unpack(x, self.fit_c)
        g = RefitParams(**{n: np.zeros_like(getattr(p, n)) for n in _ORDER})
        shift, _, deff, lam, regk = self.task_shift(p)
        # --- unit observations ---
        a_r = p.theta[d.ro_version] + shift[d.ro_task]
        z = a_r[d.rid] - p.b[d.ob_unit]
        terms = rollout_terms(z, d.ob_y, d.starts, d.nodes, d.log_weights, d.eta_sd)
        nll = -float(np.dot(d.ro_count, terms.log_lik))
        d_ar = -d.ro_count * terms.grad_rollout
        g.b += np.bincount(
            d.ob_unit, weights=d.ro_count[d.rid] * terms.grad_obs, minlength=len(p.b)
        )
        g.theta += np.bincount(d.ro_version, weights=d_ar, minlength=len(p.theta))
        d_shift = np.bincount(d.ro_task, weights=d_ar, minlength=self.n_t)
        # --- regressions ---
        d_regk = np.zeros(self.n_t)
        if self.reg_mask.any():
            m = self.reg_mask
            ver, task = d.ro_version[m], d.ro_task[m]
            fam = d.t_family[task]
            spv, spn = softplus(p.gv), softplus(p.gn)
            s = p.g0[fam] + spv[fam] * p.theta[ver] - spn[fam] * d.t_load[task] + regk[task]
            reg = d.ro_reg[m].astype(np.float64)
            cnt = d.ro_count[m]
            nll += float(np.dot(cnt, reg * softplus(s) + (1.0 - reg) * softplus(-s)))
            ds = -cnt * ((1.0 - reg) - sigmoid(s))
            n_f = len(p.g0)
            g.g0 += np.bincount(fam, weights=ds, minlength=n_f)
            g.gv += np.bincount(fam, weights=ds * p.theta[ver], minlength=n_f) * sigmoid(p.gv)
            g.gn -= np.bincount(fam, weights=ds * d.t_load[task], minlength=n_f) * sigmoid(p.gn)
            g.theta += np.bincount(ver, weights=ds * spv[fam], minlength=len(p.theta))
            d_regk = np.bincount(task, weights=ds, minlength=self.n_t)
        g.k_reg += np.bincount(d.tk_knob, weights=d_regk[d.tk_task] * d.tk_val, minlength=self.n_k)
        # --- task shift chain rule ---
        if self.fit_c:
            g.c += d_shift
        d_eff = np.bincount(d.tk_knob, weights=d_shift[d.tk_task] * d.tk_val, minlength=self.n_k)
        g.k_raw += d_eff * deff
        d_lam = -np.bincount(d.t_family, weights=d_shift * d.t_load, minlength=len(lam))
        g.lam_raw += d_lam * sigmoid(p.lam_raw)
        # --- priors ---
        nll += self._priors(p, g)
        return nll, g.pack(self.fit_c)

    def _priors(self, p: RefitParams, g: RefitParams) -> float:
        d = self.d
        nll = 0.0
        # theta: roots ~ N(mu, s^2); children ~ N(theta_parent, tau^2Delta)
        root = d.v_parent < 0
        if root.any():
            r = (p.theta[root] - d.v_pmean[root]) / d.v_psd[root] ** 2
            nll += 0.5 * float(np.sum(r * (p.theta[root] - d.v_pmean[root])))
            g.theta[root] += r
        child = ~root
        if child.any():
            idx = np.flatnonzero(child)
            par = d.v_parent[idx]
            q = d.step_var()[idx]
            diff = p.theta[idx] - p.theta[par]
            nll += 0.5 * float(np.sum(diff * diff / q))
            g.theta[idx] += diff / q
            np.add.at(g.theta, par, -diff / q)
        # b_u ~ N(w*x + rho_repo, sigma_b^2)
        mean_b = np.bincount(d.uf_unit, weights=p.w[d.uf_feat] * d.uf_val, minlength=len(p.b))
        mean_b += p.rho[d.u_repo]
        rb = (p.b - mean_b) / d.b_sd**2
        nll += 0.5 * float(np.sum(rb * (p.b - mean_b)))
        g.b += rb
        g.w -= np.bincount(d.uf_feat, weights=rb[d.uf_unit] * d.uf_val, minlength=len(p.w))
        g.rho -= np.bincount(d.u_repo, weights=rb, minlength=len(p.rho))
        # rho ~ N(rho_bar, sigma_rho^2)
        rr = (p.rho - d.rho0) / d.rho_sd**2
        nll += 0.5 * float(np.sum(rr * (p.rho - d.rho0)))
        g.rho += rr
        # c ~ N(0, sigma_c^2)
        if self.fit_c:
            nll += 0.5 * float(np.sum(p.c * p.c)) / d.c_sd**2
            g.c += p.c / d.c_sd**2
        # weak priors on population parameters
        for name, mean, sd in (
            ("w", d.w0, W_SD),
            ("k_raw", d.k_raw0, KNOB_RAW_SD),
            ("k_reg", np.zeros_like(p.k_reg), REG_KNOB_SD),
            ("lam_raw", d.lam0, LOAD_RAW_SD),
            ("g0", d.g00, REG_INTERCEPT_SD),
            ("gv", d.gv0, REG_SLOPE_RAW_SD),
            ("gn", d.gn0, REG_SLOPE_RAW_SD),
        ):
            val: FloatArray = getattr(p, name)
            diff = val - mean
            nll += 0.5 * float(np.sum(diff * diff)) / sd**2
            grad: FloatArray = getattr(g, name)
            grad += diff / sd**2
        return nll

    def laplace(self, p: RefitParams) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Diagonal Laplace variances of theta, b, c and rho at ``p``."""
        d = self.d
        shift, *_ = self.task_shift(p)
        a_r = p.theta[d.ro_version] + shift[d.ro_task]
        z = a_r[d.rid] - p.b[d.ob_unit]
        t = rollout_terms(z, d.ob_y, d.starts, d.nodes, d.log_weights, d.eta_sd, hessian=True)
        assert t.hess_obs is not None and t.hess_rollout is not None  # requested above
        h_obs = np.maximum(-t.hess_obs * d.ro_count[d.rid], 0.0)
        h_roll = np.maximum(-t.hess_rollout * d.ro_count, 0.0)
        prec_b = np.bincount(d.ob_unit, weights=h_obs, minlength=len(p.b)) + 1.0 / d.b_sd**2
        prec_t = np.bincount(d.ro_version, weights=h_roll, minlength=len(p.theta))
        if self.reg_mask.any():
            m = self.reg_mask
            ver, task = d.ro_version[m], d.ro_task[m]
            fam = d.t_family[task]
            spv = softplus(p.gv)
            _, _, _, _, regk = self.task_shift(p)
            s = p.g0[fam] + spv[fam] * p.theta[ver] - softplus(p.gn)[fam] * d.t_load[task]
            s = s + regk[task]
            sg = sigmoid(s)
            prec_t += np.bincount(
                ver, weights=d.ro_count[m] * sg * (1.0 - sg) * spv[fam] ** 2, minlength=len(p.theta)
            )
        root = d.v_parent < 0
        prec_t[root] += 1.0 / d.v_psd[root] ** 2
        child = np.flatnonzero(~root)
        q = d.step_var()[child]
        prec_t[child] += 1.0 / q
        np.add.at(prec_t, d.v_parent[child], 1.0 / q)
        n_t = len(p.c)
        if self.fit_c:
            prec_c = np.bincount(d.ro_task, weights=h_roll, minlength=n_t) + 1.0 / d.c_sd**2
            c_var = 1.0 / prec_c
        else:
            c_var = np.zeros(n_t)
        n_units = np.bincount(d.u_repo, minlength=len(p.rho)).astype(np.float64)
        rho_var = 1.0 / (1.0 / d.rho_sd**2 + n_units / d.b_sd**2)
        return 1.0 / np.maximum(prec_t, 1e-9), 1.0 / prec_b, c_var, rho_var

    def scales(self, p: RefitParams) -> FloatArray:
        """``sqrt`` of an approximate Hessian diagonal (packed like :meth:`RefitParams.pack`)."""
        d = self.d
        theta_var, b_var, c_var, rho_var = self.laplace(p)
        lens = np.diff(np.append(d.starts, len(d.ob_unit))).astype(np.float64)
        # Fisher information of a rollout-wide shift, roughly 0.2 per unit observation.
        task_w = np.bincount(d.ro_task, weights=0.2 * d.ro_count * lens, minlength=self.n_t)
        _, deff = _knob_effect(p.k_raw, d.k_sign)
        n_f = len(p.lam_raw)
        k_h = np.bincount(d.tk_knob, weights=task_w[d.tk_task] * d.tk_val**2, minlength=self.n_k)
        lam_h = np.bincount(d.t_family, weights=task_w * d.t_load**2, minlength=n_f)
        reg_w = np.where(self.reg_mask, 0.05 * d.ro_count, 0.0)
        reg_t = np.bincount(d.ro_task, weights=reg_w, minlength=self.n_t)
        fam_reg = np.bincount(d.t_family, weights=reg_t, minlength=n_f)
        theta2 = np.bincount(d.ro_version, weights=reg_w, minlength=len(p.theta)) @ (p.theta**2)
        w_h = np.bincount(d.uf_feat, weights=d.uf_val**2, minlength=len(p.w)) / d.b_sd**2
        prec = RefitParams(
            theta=1.0 / theta_var,
            b=1.0 / b_var,
            c=1.0 / np.maximum(c_var, 1e-12) if self.fit_c else np.ones(len(p.c)),
            rho=1.0 / rho_var,
            w=w_h + 1.0 / W_SD**2,
            k_raw=k_h * deff**2 + 1.0 / KNOB_RAW_SD**2,
            k_reg=np.bincount(d.tk_knob, weights=reg_t[d.tk_task] * d.tk_val**2, minlength=self.n_k)
            + 1.0 / REG_KNOB_SD**2,
            lam_raw=lam_h * sigmoid(p.lam_raw) ** 2 + 1.0 / LOAD_RAW_SD**2,
            g0=fam_reg + 1.0 / REG_INTERCEPT_SD**2,
            gv=theta2 * sigmoid(p.gv) ** 2 / max(n_f, 1) + 1.0 / REG_SLOPE_RAW_SD**2,
            gn=np.bincount(d.t_family, weights=reg_t * d.t_load**2, minlength=n_f)
            * sigmoid(p.gn) ** 2
            + 1.0 / REG_SLOPE_RAW_SD**2,
        )
        return np.sqrt(prec.pack(self.fit_c))


def run_refit(data: RefitData, start: RefitParams, max_iter: int = 200) -> RefitResult:
    """Minimize the negative log posterior from ``start`` (warm start) with L-BFGS-B.

    The problem is diagonally preconditioned: L-BFGS works on ``u = x * sqrt(H_ii)`` with an
    approximate Hessian diagonal, because abilities (thousands of observations each) and unit
    difficulties (a few each) differ in curvature by orders of magnitude.
    """
    fit_c = data.c_sd > 0
    obj = _Objective(data, start, fit_c)
    x0 = start.pack(fit_c)
    nll0, _ = obj(x0)
    scale = obj.scales(start)

    def scaled(u: FloatArray) -> tuple[float, FloatArray]:
        f, g = obj(u / scale)
        return f, g / scale

    res = minimize(
        scaled,
        x0 * scale,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-9, "gtol": 1e-4},
    )
    x = np.asarray(res.x, dtype=np.float64) / scale
    nll1 = float(res.fun)
    if not np.all(np.isfinite(x)) or nll1 > nll0:
        # Never accept a worse point (e.g. a failed line search); keep the warm start.
        x, nll1 = x0, nll0
    params = start.unpack(x, fit_c)
    params = RefitParams(**{n: np.array(getattr(params, n), dtype=np.float64) for n in _ORDER})
    theta_var, b_var, c_var, rho_var = obj.laplace(params)
    return RefitResult(
        params=params,
        theta_var=theta_var,
        b_var=b_var,
        c_var=c_var,
        rho_var=rho_var,
        nll_before=nll0,
        nll_after=nll1,
        iterations=int(res.nit),
        converged=bool(res.success),
    )
