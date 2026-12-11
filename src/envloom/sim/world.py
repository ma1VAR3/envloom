"""Synthetic ground truth: repositories, units with features, and the true success model.

The default generative structure is exactly the one the difficulty model assumes
(``docs/06`` §2), so the model is well specified on it::

    logit q(u, s, r) = a_u (theta - b_u) + beta . phi(k_s) - lambda g(n_s) + c_t + iota_u + eta_r
    b_u = b_0 + w . x_u + kappa size_u^2 + rho_repo(u) + eps_u,     eps_u ~ N(0, sigma_b^2)
    rho_repo ~ N(0, sigma_rho^2),  c_t ~ N(0, sigma_c^2),  eta_r ~ N(0, sigma_eta^2)
    logit P(no regression) = gamma_0 + gamma_theta theta - gamma_n g(n_s) - gamma_d decoys

with ``a_u = 1``, ``kappa = 0``, ``iota_u = 0`` and ``g(n) = log n`` by default.
:class:`Misspecification` switches on 2PL discriminations ``a_u``, pairwise unit interactions
``iota_u``, a non-linear feature effect, another load shape, or several skills (per-skill ability
offsets drawn by each student) for robustness tests.

Every random quantity comes from :func:`envloom.seeding.make_rng` with a stable scope, so the same
:class:`WorldConfig` always yields byte-identical repos, units and truth (``docs/09``).
"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cached_property
from typing import Literal

import numpy as np
from pydantic import Field

from envloom.ids import canonical_json, make_repo_id, make_unit_id
from envloom.onboarding.asset_version import repo_asset_version
from envloom.schemas._base import KnobValue, Probability, Record
from envloom.schemas.repo import (
    CoverageInfo,
    DocsInfo,
    EnvInfo,
    Feasibility,
    ForkInfo,
    FunctionIndexInfo,
    LicenseInfo,
    PythonEnv,
    RepoProfile,
    SizeInfo,
    SourceRef,
    TestInventory,
    TestSplit,
)
from envloom.schemas.unit import Locus, Provenance, Unit
from envloom.seeding import make_rng, scope_path

__all__ = [
    "DEFAULT_KNOB_EFFECTS",
    "SYNTHETIC_FAMILY",
    "SYNTHETIC_FAMILY_VERSION",
    "SYNTHETIC_URL_SCHEME",
    "GroundTruth",
    "Misspecification",
    "RegressionTruth",
    "RepoTruth",
    "SimWorld",
    "SyntheticKnobs",
    "UnitTruth",
    "WorldConfig",
    "load_value",
]

#: Name of the synthetic task family (``envloom.sim.family``).
SYNTHETIC_FAMILY = "synthetic"
#: Version of the synthetic family; part of variant IDs.
SYNTHETIC_FAMILY_VERSION = "1"
#: Source URL scheme of synthetic repositories (``synthetic://<name>``).
SYNTHETIC_URL_SCHEME = "synthetic://"

#: True logit shift per unit of each knob (positive = easier), matching the knob directions.
DEFAULT_KNOB_EFFECTS: Mapping[str, float] = {
    "hint_level": 0.6,
    "stated_count": 0.3,
    "decoys": -0.4,
}

#: Feature names of synthetic units; ``op`` is categorical, ``hidden`` mirrors observability.
NUMERIC_FEATURES = ("size", "complexity", "log_n_tests")
#: Sign of each numeric feature's true weight (bigger, more complex: harder; more tests: easier).
_FEATURE_SIGNS = {"size": 1.0, "complexity": 1.0, "log_n_tests": -1.0, "hidden": 1.0}

# Fixed bookkeeping values: synthetic profiles never depend on the clock or the host.
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_ZERO_SHA = "0" * 64


class SyntheticKnobs(Record):
    """Knobs of the synthetic family (cross-family names from ``docs/04`` §5)."""

    hint_level: int = Field(default=0, ge=0, le=2)
    """More hints make units easier (``harder_down``)."""
    stated_count: bool = True
    """Telling the agent how many units there are makes them easier (``harder_down``)."""
    decoys: int = Field(default=0, ge=0, le=3)
    """Confounders make units harder and regressions likelier (``harder_up``)."""


class RegressionTruth(Record):
    """True regression sub-model (``docs/06`` §2.2); counts are ``1 + Poisson(extra_mean)``."""

    gamma0: float = 2.5
    gamma_theta: float = 0.3
    gamma_n: float = 0.3
    gamma_decoys: float = 0.3
    extra_mean: float = Field(default=0.5, ge=0.0)


class Misspecification(Record):
    """Departures from the difficulty model's assumptions, all off by default."""

    discrimination_sd: float = Field(default=0.0, ge=0.0)
    """``a_u = exp(N(0, sd^2))`` (2PL) instead of 1."""
    interaction_sd: float = Field(default=0.0, ge=0.0)
    """Pairwise unit effects ``iota_{uu'} ~ N(0, sd^2)``; a unit gets the mean over its co-units."""
    feature_nonlinearity: float = 0.0
    """``kappa``: adds ``kappa * size^2`` to ``b_u`` (the model's prior is linear in features)."""
    load_shape: Literal["log", "linear", "sqrt"] = "log"
    """``g(n)``: ``log n`` (model default), ``n - 1`` or ``sqrt(n) - 1``."""
    n_skills: int = Field(default=1, ge=1)
    """Units belong to skill ``op_index mod n_skills``; students draw one offset per skill."""


class WorldConfig(Record):
    """Everything that defines a synthetic world; the world is a pure function of it.

    Defaults follow ``docs/06`` §2.3 [DEFAULT]: ``sigma_b = 1.0``, ``sigma_rho = 0.7``,
    ``sigma_c = 0.3``, ``sigma_eta = 1.0``; the load ``lambda`` and knob effects are illustrative.
    """

    seed: int = Field(default=0, ge=0)
    n_repos: int = Field(default=6, ge=1)
    units_per_repo: int = Field(default=40, ge=1)
    max_units_per_function: int = Field(default=2, ge=1)
    n_ops: int = Field(default=5, ge=1)
    hidden_fraction: Probability = 0.3
    b0: float = 0.0
    feature_scale: float = Field(default=0.6, ge=0.0)
    op_scale: float = Field(default=0.5, ge=0.0)
    weights: dict[str, float] | None = None
    """Explicit true feature weights (keys: ``size``, ``complexity``, ``log_n_tests``, ``hidden``,
    ``op_1``…); missing keys are drawn from the seed."""
    sigma_b: float = Field(default=1.0, ge=0.0)
    sigma_rho: float = Field(default=0.7, ge=0.0)
    sigma_c: float = Field(default=0.3, ge=0.0)
    sigma_eta: float = Field(default=1.0, ge=0.0)
    load: float = Field(default=0.3, ge=0.0)
    knob_effects: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_KNOB_EFFECTS))
    regression: RegressionTruth = Field(default_factory=RegressionTruth)
    misspec: Misspecification = Field(default_factory=Misspecification)


class UnitTruth(Record):
    """True parameters of one unit."""

    unit_id: str
    repo_id: str
    b: float
    """Difficulty ``b_u`` (includes the repo offset)."""
    feature_part: float
    """``b_0 + w * x_u (+ kappa * size^2)``: what the features alone explain."""
    a: float = 1.0
    skill: int = 0


class RepoTruth(Record):
    """True parameters of one repository."""

    repo_id: str
    repo_asset_version: str
    rho: float


class GroundTruth(Record):
    """All true world parameters, for recovery metrics of the difficulty model."""

    weights: dict[str, float]
    b0: float
    sigma_b: float
    sigma_rho: float
    sigma_c: float
    sigma_eta: float
    load: float
    knob_effects: dict[str, float]
    regression: RegressionTruth
    misspec: Misspecification
    repos: list[RepoTruth]
    units: list[UnitTruth]


def load_value(n: int, shape: str = "log") -> float:
    """``g(n)`` of the load term; 0 for a single unit under every shape."""
    if n < 1:
        raise ValueError("a task needs at least one unit")
    if shape == "log":
        return math.log(n)
    if shape == "linear":
        return float(n - 1)
    if shape == "sqrt":
        return math.sqrt(n) - 1.0
    raise ValueError(f"unknown load shape {shape!r}")


def _knob_phi(value: KnobValue) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"synthetic knobs must be numeric or boolean, got {value!r}")


def _std_normal(seed: int, *scope: str) -> float:
    return float(make_rng(seed, *scope).standard_normal())


class SimWorld:
    """A generated synthetic world: repo profiles, validated units and their ground truth.

    Build it with :meth:`generate`. Instances are read-only.
    """

    def __init__(
        self,
        config: WorldConfig,
        repos: Sequence[RepoProfile],
        units: Sequence[Unit],
        truth: GroundTruth,
    ) -> None:
        self.config = config
        self.repos: tuple[RepoProfile, ...] = tuple(repos)
        self.units: tuple[Unit, ...] = tuple(units)
        self.truth = truth
        self._units = {u.unit_id: u for u in self.units}
        self._unit_truth = {t.unit_id: t for t in truth.units}
        self._repo_truth = {t.repo_id: t for t in truth.repos}

    # --- construction ---
    @classmethod
    def generate(cls, config: WorldConfig | None = None) -> "SimWorld":
        """Generate the world defined by ``config`` (defaults if ``None``); deterministic."""
        cfg = config or WorldConfig()
        weights = _true_weights(cfg)
        repos: list[RepoProfile] = []
        units: list[Unit] = []
        repo_truth: list[RepoTruth] = []
        unit_truth: list[UnitTruth] = []
        for r in range(cfg.n_repos):
            profile = _repo_profile(cfg, r)
            rav = repo_asset_version(profile)
            rho = cfg.sigma_rho * _std_normal(cfg.seed, "sim", "world", "repo", str(r), "rho")
            repos.append(profile)
            repo_truth.append(RepoTruth(repo_id=profile.repo_id, repo_asset_version=rav, rho=rho))
            for unit, ut in _repo_units(cfg, r, profile, rav, rho, weights):
                units.append(unit)
                unit_truth.append(ut)
        truth = GroundTruth(
            weights=weights,
            b0=cfg.b0,
            sigma_b=cfg.sigma_b,
            sigma_rho=cfg.sigma_rho,
            sigma_c=cfg.sigma_c,
            sigma_eta=cfg.sigma_eta,
            load=cfg.load,
            knob_effects=dict(cfg.knob_effects),
            regression=cfg.regression,
            misspec=cfg.misspec,
            repos=repo_truth,
            units=unit_truth,
        )
        return cls(cfg, repos, units, truth)

    # --- lookups ---
    @cached_property
    def repo_ids(self) -> tuple[str, ...]:
        """Repository IDs in generation order."""
        return tuple(r.repo_id for r in self.repos)

    def repo(self, repo_id: str) -> RepoProfile:
        """The profile of a synthetic repository."""
        for profile in self.repos:
            if profile.repo_id == repo_id:
                return profile
        raise KeyError(f"unknown synthetic repository {repo_id!r}")

    def unit(self, unit_id: str) -> Unit:
        """A unit by ID."""
        try:
            return self._units[unit_id]
        except KeyError:
            raise KeyError(f"unknown synthetic unit {unit_id!r}") from None

    def units_of(self, repo_id: str) -> list[Unit]:
        """Units of one repository, sorted by ID."""
        return sorted((u for u in self.units if u.repo_id == repo_id), key=lambda u: u.unit_id)

    def unit_truth(self, unit_id: str) -> UnitTruth:
        """True parameters of a unit."""
        try:
            return self._unit_truth[unit_id]
        except KeyError:
            raise KeyError(f"unknown synthetic unit {unit_id!r}") from None

    def true_b(self, unit_id: str) -> float:
        """True difficulty ``b_u``."""
        return self.unit_truth(unit_id).b

    def true_rho(self, repo_id: str) -> float:
        """True repository offset ``rho``."""
        return self._repo_truth[repo_id].rho

    # --- per-task terms ---
    def knobs(self, knobs: Mapping[str, KnobValue] | None) -> SyntheticKnobs:
        """Knob values with defaults filled in (validated)."""
        return SyntheticKnobs.model_validate(dict(knobs or {}))

    def knob_shift(self, knobs: Mapping[str, KnobValue] | None) -> float:
        """``beta * phi(k)``: the true logit shift of a knob setting (positive = easier)."""
        resolved = self.knobs(knobs).model_dump()
        return sum(
            self.config.knob_effects.get(name, 0.0) * _knob_phi(value)
            for name, value in sorted(resolved.items())
        )

    def task_residual(self, variant_id: str) -> float:
        """Per-task residual ``c_t ~ N(0, sigma_c^2)``, keyed by variant, shared across versions."""
        if self.config.sigma_c == 0.0:
            return 0.0
        return self.config.sigma_c * _std_normal(
            self.config.seed, "sim", "world", "task", variant_id
        )

    def interaction(self, unit_a: str, unit_b: str) -> float:
        """Symmetric pairwise effect ``iota_{ab}`` (0 unless ``misspec.interaction_sd > 0``)."""
        sd = self.config.misspec.interaction_sd
        if sd == 0.0 or unit_a == unit_b:
            return 0.0
        lo, hi = sorted((unit_a, unit_b))
        return sd * _std_normal(self.config.seed, "sim", "world", "pair", lo, hi)

    def load_term(self, n: int) -> float:
        """``lambda * g(n)``."""
        return self.config.load * load_value(n, self.config.misspec.load_shape)

    def unit_logits(
        self,
        unit_ids: Sequence[str],
        knobs: Mapping[str, KnobValue] | None,
        variant_id: str,
        thetas: Sequence[float],
    ) -> np.ndarray:
        """Per-unit success logits before the rollout effect ``eta``.

        Args:
            unit_ids: Units of the task (at least one).
            knobs: The task's knob values (defaults filled in).
            variant_id: Identity of the task's variant (for ``c_t``).
            thetas: The student's ability for each unit (its repo and skill).

        Returns:
            ``a_u (theta_u - b_u) + beta . phi - lambda g(n) + c_t + iota_u`` per unit, in the
            order of ``unit_ids``.
        """
        ids = list(unit_ids)
        if not ids or len(ids) != len(thetas):
            raise ValueError("need one ability per unit and at least one unit")
        shared = self.knob_shift(knobs) - self.load_term(len(ids)) + self.task_residual(variant_id)
        out = np.empty(len(ids), dtype=np.float64)
        for i, (uid, theta) in enumerate(zip(ids, thetas, strict=True)):
            t = self.unit_truth(uid)
            inter = 0.0
            if len(ids) > 1 and self.config.misspec.interaction_sd > 0.0:
                inter = sum(self.interaction(uid, o) for o in ids if o != uid) / (len(ids) - 1)
            out[i] = t.a * (theta - t.b) + shared + inter
        return out

    def no_regression_probability(
        self, n_units: int, knobs: Mapping[str, KnobValue] | None, theta: float
    ) -> float:
        """``P(no regression)`` of the true regression sub-model."""
        g = self.config.regression
        decoys = self.knobs(knobs).decoys
        z = (
            g.gamma0
            + g.gamma_theta * theta
            - g.gamma_n * load_value(n_units, self.config.misspec.load_shape)
            - g.gamma_decoys * decoys
        )
        return _sigmoid(z)


# --- generation helpers ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _true_weights(cfg: WorldConfig) -> dict[str, float]:
    """Feature weights: given ones win; the rest are drawn with the documented signs."""
    given = dict(cfg.weights or {})
    rng = make_rng(cfg.seed, "sim", "world", "weights")
    drawn: dict[str, float] = {}
    for name in (*NUMERIC_FEATURES, "hidden"):
        drawn[name] = _FEATURE_SIGNS[name] * cfg.feature_scale * abs(float(rng.standard_normal()))
    for k in range(1, cfg.n_ops):
        drawn[f"op_{k}"] = cfg.op_scale * float(rng.standard_normal())
    unknown = sorted(set(given) - set(drawn))
    if unknown:
        raise ValueError(f"unknown feature weights {unknown}; known: {sorted(drawn)}")
    drawn.update(given)
    return dict(sorted(drawn.items()))


def _repo_profile(cfg: WorldConfig, index: int) -> RepoProfile:
    name = f"synth{index:03d}"
    url = f"{SYNTHETIC_URL_SCHEME}{name}"
    archive = hashlib.sha256(canonical_json({"seed": cfg.seed, "repo": index})).hexdigest()
    repo_id = make_repo_id(name, url, "v0", archive)
    n_functions = cfg.units_per_repo  # upper bound; enough for the function index summary
    return RepoProfile(
        repo_id=repo_id,
        name=name,
        source=SourceRef(url=url, ref="v0", archive_sha256=archive, retrieved_at=_EPOCH),
        license=LicenseInfo(spdx="MIT", files=[], permissive=True, notes="synthetic"),
        python=PythonEnv(version="3.12", requires=[]),
        fork=ForkInfo(namespace=name, rename_map={}),
        env=EnvInfo(base_image_digest="synthetic", dockerfile_sha256=_ZERO_SHA),
        tests=TestInventory(total=0, collected_ids_file="", runtime_s=0.0, clean_pass_rate=1.0),
        split=TestSplit(visible_file="", hidden_file="", seed=cfg.seed, ratio=0.5),
        coverage=CoverageInfo(db="", line_rate=0.0, per_test_contexts=False),
        docs=DocsInfo(index_file="", passages=0, sources=[], api_doc_coverage=0.0),
        functions=FunctionIndexInfo(index_file="", count=n_functions, public=n_functions),
        size=SizeInfo(loc=0, files=0, modules=0),
        feasibility=Feasibility(score=1.0, checks=[], recommendation="accept"),
        status="accepted",
        tool_version="envloom.sim",
        artifact_sha256={"synthetic": archive},
    )


def _repo_units(
    cfg: WorldConfig,
    repo_index: int,
    profile: RepoProfile,
    rav: str,
    rho: float,
    weights: Mapping[str, float],
) -> list[tuple[Unit, UnitTruth]]:
    rid = str(repo_index)
    rng = make_rng(cfg.seed, "sim", "world", "repo", rid, "units")
    out: list[tuple[Unit, UnitTruth]] = []
    fn = 0
    left_in_fn = 0
    for i in range(cfg.units_per_repo):
        if left_in_fn == 0:
            fn += 1
            left_in_fn = int(rng.integers(1, cfg.max_units_per_function + 1))
        left_in_fn -= 1
        size = float(rng.standard_normal())
        complexity = 0.5 * size + math.sqrt(0.75) * float(rng.standard_normal())
        n_tests = 1 + int(rng.poisson(3.0))
        op = int(rng.integers(0, cfg.n_ops))
        hidden = bool(rng.random() < cfg.hidden_fraction)
        eps = float(rng.standard_normal())
        log_a = float(rng.standard_normal())
        features: dict[str, float | int | str | bool] = {
            "size": round(size, 6),
            "complexity": round(complexity, 6),
            "n_tests": n_tests,
            "op": f"op_{op}",
            "hidden": hidden,
        }
        x = {
            "size": features["size"],
            "complexity": features["complexity"],
            "log_n_tests": math.log1p(n_tests) - math.log1p(4.0),
            "hidden": 1.0 if hidden else 0.0,
        }
        part = cfg.b0 + sum(weights[k] * float(v) for k, v in sorted(x.items()))
        if op > 0:
            part += weights[f"op_{op}"]
        part += cfg.misspec.feature_nonlinearity * float(x["size"]) ** 2
        b = part + rho + cfg.sigma_b * eps
        a = math.exp(cfg.misspec.discrimination_sd * log_a)
        qualname = f"mod_{fn // 10}.fn_{fn}"
        unit_id = make_unit_id(rav, SYNTHETIC_FAMILY, {"index": i, "features": features})
        unit = Unit(
            unit_id=unit_id,
            repo_id=profile.repo_id,
            repo_asset_version=rav,
            family=SYNTHETIC_FAMILY,
            family_version=SYNTHETIC_FAMILY_VERSION,
            kind="synthetic",
            locus=Locus(
                file=f"{profile.name}/mod_{fn // 10}.py",
                qualname=qualname,
                line_start=1,
                line_end=10,
            ),
            exclusivity_keys=[qualname],
            observability="hidden" if hidden else "visible",
            evidence={"index": i},
            features=features,
            source="other",
            provenance=Provenance(
                generator="envloom.sim",
                seed_path=scope_path("sim", "world", "repo", rid, "units"),
            ),
            status="validated",
        )
        truth = UnitTruth(
            unit_id=unit_id,
            repo_id=profile.repo_id,
            b=b,
            feature_part=part,
            a=a,
            skill=op % cfg.misspec.n_skills,
        )
        out.append((unit, truth))
    return out
