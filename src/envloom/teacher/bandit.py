"""The v1 teacher: a Bayesian structured bandit (``docs/07``, D-08, D-09).

:class:`BanditTeacher` implements :class:`envloom.teacher.Teacher` against a
:class:`envloom.teacher.TeacherContext`:

1. **Candidates** (``docs/07`` §6): archive and prefetched tasks of training repos (deduplicated
   by normalized knobs, filtered by ``max_task_reuse``), plus model-guided subset search
   (:mod:`envloom.teacher.search`) from seed units drawn by unit novelty: one seed per unseen
   repo (T2), the rest spread over repos and their families per the family mix.
2. **Scoring** (§3, §4): one Thompson draw shared by all candidates; see
   :mod:`envloom.teacher.scoring`.
3. **Selection** (§8): greedy maximization of the summed score minus pairwise diversity penalties
   (same repo, shared module, unit Jaccard overlap; scaled by ``1/sqrt(n)``), under hard caps:
   per-task reuse, repo share of the last ``window`` proposals (when at least 5 repos are active),
   family share within :data:`FAMILY_TOLERANCE` of the mix, and the explore floor. Caps that
   cannot be met with the candidates at hand are relaxed (family, then repo) rather than
   returning a short batch. Ties go to a derived-RNG rank.
4. **Holdout** (§5): :mod:`envloom.teacher.holdout`.

All randomness comes from the ``rng`` passed to :meth:`BanditTeacher.propose` and
:meth:`BanditTeacher.prefetch_targets`, so the same state, context, model and ``rng`` give the
same proposal byte for byte (``docs/09``).
"""

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from pydantic import JsonValue
from scipy import sparse

from envloom.config.models import TeacherConfig
from envloom.difficulty._arrays import FloatArray
from envloom.difficulty.base import DifficultyModel, PosteriorSample, Prediction
from envloom.families.base import KNOB_DRIVEN_KINDS
from envloom.ids import make_variant_id
from envloom.schemas._base import RewardMode
from envloom.schemas.events import CandidateRecord, ExplorationAdjustedPayload
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantOrigin, VariantSpec
from envloom.seeding import make_rng
from envloom.teacher.base import (
    Candidate,
    CandidateKind,
    Proposal,
    ProposalRequest,
    TeacherContext,
)
from envloom.teacher.holdout import HoldoutPlan, OverfitDetector, plan_holdout
from envloom.teacher.knobs import KnobSpace
from envloom.teacher.mix import repo_family_weights
from envloom.teacher.scoring import (
    COLD_EXPLORE_FLOOR,
    band_weight,
    cold_start_weight,
    info_bonus,
    learning_value,
    posterior_variance,
    widen_band,
)
from envloom.teacher.search import Pool, SearchResult, sample_probabilities, subset_search

__all__ = [
    "FAMILY_TOLERANCE",
    "MIN_REPOS_FOR_REPO_CAP",
    "BanditTeacher",
    "make_teacher",
]

logger = logging.getLogger(__name__)

_STATE_FORMAT = "bandit_teacher/1"

#: The repo-share cap applies from this many active training repos on (``docs/07`` §4).
MIN_REPOS_FOR_REPO_CAP = 5
#: Allowed excess of a family's share over its target share [DEFAULT].
FAMILY_TOLERANCE = 0.1
#: Scored candidates recorded in a proposal: top ``TOP_K_FACTOR * n`` plus ``n`` random others.
TOP_K_FACTOR = 2
#: Cost of a candidate that must be materialized first, and per extra unit [DEFAULT].
BUILD_COST = 1.0
UNIT_COST = 0.05
#: Seeds of the subset search per eval-only probe [DEFAULT].
PROBE_SEEDS_PER_PROBE = 4
#: Ability history kept for drift extrapolation (prefetch lookahead).
THETA_HISTORY = 8
#: Largest ability drift (logits) the prefetch lookahead extrapolates [DEFAULT].
MAX_LOOKAHEAD_DRIFT = 1.5
_ORIGIN = VariantOrigin(reason="teacher")


@dataclass(slots=True)
class _Cand:
    spec: VariantSpec
    canon: str
    kind: CandidateKind
    task_id: str | None
    tier: float
    modules: tuple[str, ...]


@dataclass(slots=True)
class _View:
    """Per-call snapshot of the context: holdout split, pools and family weights."""

    training: list[str]
    plan: HoldoutPlan
    pools: dict[tuple[str, str], Pool]
    probe_pools: dict[tuple[str, str], Pool]
    weights: dict[str, dict[str, float]]
    mix: dict[str, float]
    module_of: dict[str, str] = field(default_factory=dict)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


class BanditTeacher:
    """Thompson-sampling teacher with novelty tiers, caps and an overfitting detector.

    Args:
        context: Read-only view of the workspace and session.
        config: ``teacher:`` settings (defaults if ``None``).
        seed: Seed of the holdout split (module mode). Proposal randomness comes from the ``rng``
            arguments.
        reward_modes: Reward mode per family (default: each family's first mode); fraction modes
            score by predicted reward variance.
        beam_width: Drafts kept per seed in the subset search (1 = greedy; ``docs/07`` §6
            suggests 4 for a small beam).
    """

    def __init__(
        self,
        context: TeacherContext,
        config: TeacherConfig | None = None,
        *,
        seed: int = 0,
        reward_modes: Mapping[str, RewardMode] | None = None,
        beam_width: int = 1,
    ) -> None:
        if beam_width < 1:
            raise ValueError("beam_width must be at least 1")
        self.context = context
        self.config = config or TeacherConfig()
        self.seed = seed
        self.beam_width = beam_width
        self._reward_modes = dict(reward_modes or {})
        self._knob_spaces: dict[str, KnobSpace] = {}
        self._pool_cache: dict[tuple[str, str, bool], tuple[tuple[str, ...], Pool]] = {}
        self._plan_cache: tuple[tuple[object, ...], HoldoutPlan] | None = None
        self._reset()

    def _reset(self) -> None:
        self._exposures: dict[str, int] = {}
        self._unit_seen: dict[str, int] = {}
        self._repo_seen: dict[str, int] = {}
        self._module_seen: dict[str, int] = {}
        self._window: list[tuple[str, str]] = []
        self._n_proposals = 0
        self._policy_version: str | None = None
        self._steps = 0
        self._theta: list[tuple[int, float, float]] = []
        self._probe_due = True
        self._steps_at_probe = 0
        self._detector = OverfitDetector()
        self._adjustments: list[ExplorationAdjustedPayload] = []

    # ------------------------------------------------------------------ public extras
    @property
    def exploration_multiplier(self) -> float:
        """Current multiplier of T2 weight and unit-novelty exponent (``docs/07`` §5)."""
        return self._detector.multiplier

    def drain_adjustments(self) -> list[ExplorationAdjustedPayload]:
        """``exploration_adjusted`` payloads since the last call, for the session to log."""
        out, self._adjustments = self._adjustments, []
        return out

    def holdout_plan(self) -> HoldoutPlan:
        """The current holdout split (repo or module mode)."""
        return self._view().plan

    def diagnostics(self) -> dict[str, JsonValue]:
        """Teacher status for session status reports (JSON)."""
        theta = self._theta[-1] if self._theta else None
        gap = self._detector.gap
        rate = self._detector.gap_rate()
        return {
            "proposals": self._n_proposals,
            "train_steps": self._steps,
            "policy_version": self._policy_version,
            "theta_train": theta[1] if theta else None,
            "theta_holdout": theta[1] - gap if theta and gap is not None else None,
            "holdout_gap": gap,
            "holdout_gap_per_1k": rate,
            "exploration_multiplier": self._detector.multiplier,
            "probe_due": self._probe_due,
            "repos_used": len(self._repo_seen),
            "units_used": len(self._unit_seen),
        }

    # ------------------------------------------------------------------ context view
    def _knobs(self, family: str) -> KnobSpace:
        space = self._knob_spaces.get(family)
        if space is None:
            space = self._knob_spaces[family] = KnobSpace(self.context.family(family))
        return space

    def _reward_mode(self, family: str) -> RewardMode:
        mode = self._reward_modes.get(family)
        if mode is None:
            mode = self.context.family(family).reward_modes()[0]
            self._reward_modes[family] = mode
        return mode

    def _pool(self, repo: str, family: str, units: Sequence[Unit], probe: bool) -> Pool | None:
        if not units:
            return None
        ids = tuple(u.unit_id for u in units)
        cached = self._pool_cache.get((repo, family, probe))
        if cached is not None and cached[0] == ids:
            return cached[1]
        plugin = self.context.family(family)
        pool = Pool(
            repo_id=repo,
            family=family,
            family_version=plugin.version,
            units=tuple(units),
            constraints=plugin.constraints(),
            knob_space=self._knobs(family),
        )
        self._pool_cache[(repo, family, probe)] = (ids, pool)
        return pool

    def _view(self) -> _View:
        ctx = self.context
        holdout = sorted(ctx.holdout_repos())
        training = sorted(r for r in ctx.training_repos() if r not in set(holdout))
        mix = {f: float(w) for f, w in sorted(ctx.family_mix().items()) if w > 0}
        units: dict[tuple[str, str], list[Unit]] = {}
        families: dict[str, list[str]] = {}
        for repo in [*training, *holdout]:
            families[repo] = [f for f in ctx.families(repo) if f in mix]
            for fam in families[repo]:
                units[(repo, fam)] = [
                    u
                    for u in ctx.units(repo, fam)
                    if u.status == "validated" and u.kind not in KNOB_DRIVEN_KINDS
                ]
        by_repo: dict[str, list[Unit]] = {}
        for (repo, _), us in sorted(units.items()):
            by_repo.setdefault(repo, []).extend(us)
        min_repos = self.config.holdout.min_repos_for_repo_holdout
        key: tuple[object, ...] = (
            tuple(training),
            tuple(holdout),
            min_repos,
            tuple((r, len(us)) for r, us in sorted(by_repo.items())),
        )
        if self._plan_cache is not None and self._plan_cache[0] == key:
            plan = self._plan_cache[1]
        else:
            plan = plan_holdout(training, holdout, by_repo, seed=self.seed, min_repos=min_repos)
            self._plan_cache = (key, plan)
        pools: dict[tuple[str, str], Pool] = {}
        probe_pools: dict[tuple[str, str], Pool] = {}
        module_of: dict[str, str] = {}
        for (repo, fam), us in sorted(units.items()):
            train_units = [u for u in us if plan.is_training_unit(u.unit_id, repo)]
            probe_units = [u for u in us if plan.is_probe_unit(u.unit_id, repo)]
            for pool_map, members, probe in (
                (pools, train_units, False),
                (probe_pools, probe_units, True),
            ):
                pool = self._pool(repo, fam, members, probe)
                if pool is not None:
                    pool_map[(repo, fam)] = pool
            for u in us:
                if u.locus is not None:
                    module_of[u.unit_id] = f"{repo}:{u.locus.file}"
        weights: dict[str, dict[str, float]] = {}
        for repo in training:
            fams = [f for f in families[repo] if (repo, f) in pools]
            w = repo_family_weights(mix, fams)
            if w:
                weights[repo] = w
        return _View(
            training=[r for r in training if r in weights],
            plan=plan,
            pools=pools,
            probe_pools=probe_pools,
            weights=weights,
            mix=mix,
            module_of=module_of,
        )

    # ------------------------------------------------------------------ helpers
    def _canon(self, spec: VariantSpec) -> str | None:
        knobs = self._knobs(spec.family).normalize(spec.knobs)
        if knobs is None:
            return None
        return make_variant_id(
            spec.repo_asset_version, spec.family, spec.family_version, spec.unit_ids, knobs
        )

    def _modules(self, view: _View, spec: VariantSpec) -> tuple[str, ...]:
        return tuple(sorted({view.module_of[u] for u in spec.unit_ids if u in view.module_of}))

    def _kind_tier(
        self, view: _View, canon: str, repo: str, modules: Sequence[str]
    ) -> tuple[CandidateKind, float]:
        nov = self.config.novelty
        mult = self._detector.multiplier
        exposures = self._exposures.get(canon, 0)
        if exposures > 0:
            return "reuse", nov.reuse / math.sqrt(1.0 + exposures)
        if self._repo_seen.get(repo, 0) == 0:
            return "new_repo", nov.new_repo * mult
        if view.plan.mode == "module" and any(self._module_seen.get(m, 0) == 0 for m in modules):
            # D-33: with few repos, a new module counts like a new repo (label stays T1).
            return "new_variant", nov.new_repo * mult
        return "new_variant", nov.new_variant

    def _ability(self, model: DifficultyModel, version: str | None) -> tuple[float, float] | None:
        ability = getattr(model, "ability", None)
        if not callable(ability):
            return None
        mean, sd = ability(version)
        return float(mean), float(sd)

    def _band(
        self, model: DifficultyModel, version: str | None
    ) -> tuple[tuple[float, float], float]:
        """Effective band and explore floor after cold-start widening (``docs/07`` §9)."""
        cfg = self.config
        band = (0.3, 0.9) if cfg.objective == "sft_harvest" else (cfg.band[0], cfg.band[1])
        ab = self._ability(model, version)
        w = cold_start_weight(ab[1] if ab else None)
        floor = cfg.caps.explore_floor
        floor = floor + w * (max(COLD_EXPLORE_FLOOR, floor) - floor)
        return widen_band(band, w), floor

    def _predict(
        self, model: DifficultyModel, specs: Sequence[VariantSpec], version: str
    ) -> list[Prediction]:
        many = getattr(model, "predict_many", None)
        if callable(many):
            return cast(list[Prediction], many(specs, version))
        return [model.predict(s, version) for s in specs]

    def _unit_novelty(self, unit_ids: Sequence[str]) -> float:
        if not unit_ids:
            return 1.0
        vals = [1.0 / math.sqrt(1.0 + self._unit_seen.get(u, 0)) for u in unit_ids]
        return sum(vals) / len(vals)

    # ------------------------------------------------------------------ candidates
    def _archive(self, view: _View) -> dict[str, _Cand]:
        out: dict[str, _Cand] = {}
        cap = self.config.caps.max_task_reuse
        items = [*self.context.ready(), *self.context.archive()]
        for cand in sorted(items, key=lambda c: (c.spec.variant_id, c.task_id or "")):
            spec = cand.spec
            if spec.family not in view.weights.get(spec.repo_id, {}):
                continue
            pool = view.pools.get((spec.repo_id, spec.family))
            if pool is None or any(u not in pool.index for u in spec.unit_ids):
                continue  # holdout, stale asset version or units no longer validated
            canon = self._canon(spec)
            if canon is None or self._exposures.get(canon, 0) >= cap or canon in out:
                continue
            modules = self._modules(view, spec)
            kind, tier = self._kind_tier(view, canon, spec.repo_id, modules)
            out[canon] = _Cand(spec, canon, kind, cand.task_id, tier, modules)
        return out

    def _seeds(
        self,
        view: _View,
        pools: Mapping[tuple[str, str], Pool],
        weights: Mapping[str, Mapping[str, float]],
        budget: int,
        rng: np.random.Generator,
        *,
        new_repo_first: bool,
    ) -> list[tuple[Pool, int]]:
        """Seed units: one per unseen repo (T2) first, the rest by repo x family weight."""
        seeds: list[tuple[Pool, int]] = []
        if budget <= 0 or not weights:
            return seeds
        repos = sorted(weights)
        exponent = self._detector.multiplier
        if new_repo_first:
            unseen = [r for r in repos if self._repo_seen.get(r, 0) == 0]
            if len(unseen) > budget // 2:
                order = rng.permutation(len(unseen)).tolist()
                unseen = sorted(unseen[i] for i in order[: budget // 2])
            for repo in unseen:
                fams = sorted(weights[repo])
                probs = np.array([weights[repo][f] for f in fams])
                fam = fams[int(rng.choice(len(fams), p=probs / probs.sum()))]
                seeds.append((pools[(repo, fam)], -1))
        pairs = [(r, f) for r in repos for f in sorted(weights[r])]
        pw = np.array([weights[r][f] / len(repos) for r, f in pairs])
        counts = rng.multinomial(max(budget - len(seeds), 0), pw / pw.sum()).tolist()
        for (repo, fam), count in zip(pairs, counts, strict=True):
            seeds.extend((pools[(repo, fam)], -1) for _ in range(count))
        out: list[tuple[Pool, int]] = []
        cdf: dict[tuple[str, str], FloatArray | None] = {}
        for pool, _ in seeds:
            key = (pool.repo_id, pool.family)
            if key not in cdf:
                seen = np.array([self._unit_seen.get(u, 0) for u in pool.ids], dtype=np.float64)
                nov = (1.0 / np.sqrt(1.0 + seen)) ** exponent
                if pool.constraints.require_visible > 0:
                    nov = nov * (~np.array(pool.hidden, dtype=bool))
                total = float(nov.sum())
                cdf[key] = np.cumsum(nov) / total if total > 0 else None
            cum = cdf[key]
            if cum is None:
                continue
            u = float(rng.random())
            out.append((pool, min(int(np.searchsorted(cum, u, side="right")), len(pool.ids) - 1)))
        return out

    def _search_cands(
        self,
        view: _View,
        results: Sequence[SearchResult | None],
        exclude: Mapping[str, object],
    ) -> dict[str, _Cand]:
        out: dict[str, _Cand] = {}
        cap = self.config.caps.max_task_reuse
        for res in results:
            if res is None:
                continue
            spec = res.pool.spec(res.members, res.knobs).model_copy(update={"origin": _ORIGIN})
            canon = spec.variant_id  # knobs are normalized: the spec's ID is canonical
            if canon in exclude or canon in out or self._exposures.get(canon, 0) >= cap:
                continue
            modules = self._modules(view, spec)
            kind, tier = self._kind_tier(view, canon, spec.repo_id, modules)
            out[canon] = _Cand(spec, canon, kind, None, tier, modules)
        return out

    def _candidates(
        self,
        view: _View,
        n: int,
        sample: PosteriorSample,
        version: str,
        band: tuple[float, float],
        rng: np.random.Generator,
    ) -> list[_Cand]:
        budget = self.config.candidates_per_slot * n
        archive = self._archive(view)
        if len(archive) > budget // 2:
            # Keep the archive tasks whose sampled pass probability is closest to the band center.
            keys = sorted(archive)
            probs = sample_probabilities(sample, [archive[k].spec for k in keys], version)
            dist = np.abs(probs - 0.5 * (band[0] + band[1]))
            order = sorted(range(len(keys)), key=lambda i: (float(dist[i]), keys[i]))
            archive = {keys[i]: archive[keys[i]] for i in sorted(order[: budget // 2])}
        n_search = max(budget - len(archive), budget // 2)
        seeds = self._seeds(view, view.pools, view.weights, n_search, rng, new_repo_first=True)
        results = subset_search(seeds, sample, version, band, rng, beam_width=self.beam_width)
        generated = self._search_cands(view, results, archive)
        merged = {**generated, **archive}
        return [merged[k] for k in sorted(merged)]

    # ------------------------------------------------------------------ scoring
    def _score(
        self,
        cands: Sequence[_Cand],
        model: DifficultyModel,
        sample: PosteriorSample,
        version: str,
        band: tuple[float, float],
    ) -> list[CandidateRecord]:
        cfg = self.config
        specs = [c.spec for c in cands]
        p_s = sample_probabilities(sample, specs, version)
        preds = self._predict(model, specs, version)
        p_mean = np.array([p.p_mean for p in preds])
        lo = np.array([p.p_ci90[0] for p in preds])
        hi = np.array([p.p_ci90[1] for p in preds])
        frac = np.array([self._reward_mode(s.family) == "fraction" for s in specs], dtype=bool)
        lv = learning_value(p_s, cfg.objective, cfg.group_size, upper=hi, band_high=band[1])
        if frac.any():
            r_var = np.array([p.reward_var for p in preds])
            lv_frac = learning_value(
                p_s, cfg.objective, cfg.group_size, reward_var=r_var, upper=hi, band_high=band[1]
            )
            lv = np.where(frac, lv_frac, lv)
        if cfg.objective != "frontier_eval":
            lv = lv * band_weight(p_mean, band)
        unit_exp = self._detector.multiplier
        nov = np.array(
            [
                c.tier
                * (
                    self._unit_novelty(c.spec.unit_ids) ** unit_exp
                    if cfg.novelty.unit_novelty
                    else 1.0
                )
                for c in cands
            ]
        )
        bonus = info_bonus(p_mean, posterior_variance(lo, hi), band, cfg.info_bonus)
        cost = np.array(
            [
                (0.0 if c.task_id else BUILD_COST) + UNIT_COST * max(len(c.spec.unit_ids) - 1, 0)
                for c in cands
            ]
        )
        score = lv * nov + bonus - cfg.cost_weight * cost
        return [
            CandidateRecord(
                variant_id=c.spec.variant_id,
                kind=c.kind,
                task_id=c.task_id,
                p_sample=float(p_s[i]),
                p_mean=float(p_mean[i]),
                learning_value=float(lv[i]),
                novelty=float(nov[i]),
                info_bonus=float(bonus[i]),
                cost=float(cost[i]),
                score=float(score[i]),
            )
            for i, c in enumerate(cands)
        ]

    # ------------------------------------------------------------------ selection
    def _caps(
        self, view: _View, cands: Sequence[_Cand], n: int
    ) -> tuple[dict[str, int] | None, dict[str, int] | None]:
        """Remaining allowance per repo and per family in this batch (``None``: no cap)."""
        caps = self.config.caps
        window = caps.window
        total = min(window, len(self._window) + n)
        tail_len = max(total - n, 0)
        tail = self._window[len(self._window) - tail_len :] if tail_len else []
        repo_cap: dict[str, int] | None = None
        if len(view.training) >= MIN_REPOS_FOR_REPO_CAP:
            counts = Counter(r for r, _ in tail)
            allowed = max(math.floor(caps.max_repo_share * total), 1)
            repo_cap = {r: max(allowed - counts[r], 0) for r in {c.spec.repo_id for c in cands}}
        fam_cap: dict[str, int] | None = None
        if len(view.mix) > 1:
            counts = Counter(f for _, f in tail)
            fam_cap = {
                f: max(max(math.floor((share + FAMILY_TOLERANCE) * total), 1) - counts[f], 0)
                for f, share in view.mix.items()
            }
        return repo_cap, fam_cap

    def _select(
        self,
        view: _View,
        cands: Sequence[_Cand],
        records: Sequence[CandidateRecord],
        n: int,
        explore_floor: float,
        rng: np.random.Generator,
    ) -> list[int]:
        m = len(cands)
        if m == 0:
            return []
        div = self.config.diversity
        score = np.array([r.score for r in records])
        rank = rng.permutation(m).astype(np.float64)
        repos = sorted({c.spec.repo_id for c in cands})
        fams = sorted({c.spec.family for c in cands})
        repo_idx = np.array([repos.index(c.spec.repo_id) for c in cands])
        fam_idx = np.array([fams.index(c.spec.family) for c in cands])
        explore = np.array([c.kind != "reuse" for c in cands], dtype=bool)
        unit_ids = sorted({u for c in cands for u in c.spec.unit_ids})
        uix = {u: i for i, u in enumerate(unit_ids)}
        mod_ids = sorted({mo for c in cands for mo in c.modules})
        mix_ = {mo: i for i, mo in enumerate(mod_ids)}
        rows = [i for i, c in enumerate(cands) for _ in c.spec.unit_ids]
        cols = [uix[u] for c in cands for u in c.spec.unit_ids]
        units: sparse.csr_matrix = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(m, max(len(unit_ids), 1))
        )
        mrows = [i for i, c in enumerate(cands) for _ in c.modules]
        mcols = [mix_[mo] for c in cands for mo in c.modules]
        mods: sparse.csr_matrix = sparse.csr_matrix(
            (np.ones(len(mrows)), (mrows, mcols)), shape=(m, max(len(mod_ids), 1))
        )
        sizes = np.asarray(units.sum(axis=1)).ravel()
        penalty = np.zeros(m)
        scale = 1.0 / math.sqrt(n)
        repo_cap, fam_cap = self._caps(view, cands, n)
        repo_left = np.array([repo_cap.get(r, 0) if repo_cap else n for r in repos])
        fam_left = np.array([fam_cap.get(f, 0) if fam_cap else n for f in fams])
        need_explore = min(math.ceil(explore_floor * n), int(explore.sum()))
        available = np.ones(m, dtype=bool)
        chosen: list[int] = []
        for slot in range(min(n, m)):
            remaining = n - slot
            explored = int(explore[chosen].sum()) if chosen else 0
            must_explore = need_explore - explored >= remaining
            gain = score - penalty * scale
            base = available & explore if must_explore else available
            pick = -1
            for mask in (
                base & (repo_left[repo_idx] > 0) & (fam_left[fam_idx] > 0),
                base & (repo_left[repo_idx] > 0),
                base,
                available,
            ):
                if mask.any():
                    idx = np.flatnonzero(mask)
                    order = np.lexsort((-rank[idx], gain[idx]))
                    pick = int(idx[order[-1]])
                    break
            if pick < 0:
                break
            chosen.append(pick)
            available[pick] = False
            repo_left[repo_idx[pick]] -= 1
            fam_left[fam_idx[pick]] -= 1
            # Pairwise penalties against the new pick (docs/07 §8).
            inter = np.asarray(units @ units[pick].T.toarray()).ravel()
            union = sizes + sizes[pick] - inter
            jacc = np.divide(inter, union, out=np.zeros(m), where=union > 0)
            shared_mod = np.asarray(mods @ mods[pick].T.toarray()).ravel() > 0
            penalty += (
                div.same_repo * (repo_idx == repo_idx[pick])
                + div.same_module * shared_mod
                + div.unit_overlap * jacc
            )
        return chosen

    @staticmethod
    def _scored_subset(
        records: Sequence[CandidateRecord], chosen: Sequence[int], n: int, rng: np.random.Generator
    ) -> list[CandidateRecord]:
        order = sorted(
            range(len(records)), key=lambda i: (-records[i].score, records[i].variant_id)
        )
        keep = set(order[: TOP_K_FACTOR * n]) | set(chosen)
        rest = [i for i in order if i not in keep]
        if rest:
            picks = rng.choice(len(rest), size=min(n, len(rest)), replace=False).tolist()
            keep |= {rest[i] for i in picks}
        return [records[i] for i in order if i in keep]

    # ------------------------------------------------------------------ probes
    def _probes(
        self,
        view: _View,
        model: DifficultyModel,
        sample: PosteriorSample,
        version: str,
        band: tuple[float, float],
        rng: np.random.Generator,
    ) -> list[Candidate]:
        k = self.config.holdout.probes
        if k <= 0 or not view.probe_pools:
            return []
        weights: dict[str, dict[str, float]] = {}
        for repo, fam in view.probe_pools:
            weights.setdefault(repo, {})[fam] = view.mix.get(fam, 0.0)
        weights = {r: w for r, w in weights.items() if sum(w.values()) > 0}
        seeds = self._seeds(
            view, view.probe_pools, weights, PROBE_SEEDS_PER_PROBE * k, rng, new_repo_first=False
        )
        results = subset_search(seeds, sample, version, band, rng, beam_width=self.beam_width)
        specs: dict[str, tuple[VariantSpec, str | None]] = {}
        for res in results:
            if res is not None:
                spec = res.pool.spec(res.members, res.knobs)
                specs.setdefault(spec.variant_id, (spec, None))
        for cand in self.context.archive():
            spec = cand.spec
            pool = view.probe_pools.get((spec.repo_id, spec.family))
            if pool is None or any(u not in pool.index for u in spec.unit_ids):
                continue
            canon = self._canon(spec)
            if canon is not None and (canon not in specs or specs[canon][1] is None):
                specs[canon] = (spec, cand.task_id)
        if not specs:
            return []
        keys = sorted(specs)
        preds = self._predict(model, [specs[c][0] for c in keys], version)
        center = 0.5 * (band[0] + band[1])
        order = sorted(range(len(keys)), key=lambda i: (abs(preds[i].p_mean - center), keys[i]))
        used: set[str] = set()
        out: list[Candidate] = []
        for i in order:
            spec, task_id = specs[keys[i]]
            if used.intersection(spec.unit_ids):
                continue
            used.update(spec.unit_ids)
            kind: CandidateKind = (
                "new_repo" if spec.repo_id in view.plan.holdout_repos else "new_variant"
            )
            out.append(Candidate(spec=spec, kind=kind, task_id=task_id))
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------ Teacher protocol
    def propose(
        self, request: ProposalRequest, model: DifficultyModel, rng: np.random.Generator
    ) -> Proposal:
        """Select ``request.n`` tasks and record them as exposed (``docs/07`` §3-§8)."""
        seed = int(rng.integers(0, 2**63 - 1))
        version = request.policy_version
        self._policy_version = version
        sample = model.sample(make_rng(seed, "teacher", "posterior"))
        view = self._view()
        band, floor = self._band(model, version)
        cands = self._candidates(
            view, request.n, sample, version, band, make_rng(seed, "teacher", "search")
        )
        records = self._score(cands, model, sample, version, band)
        chosen = self._select(
            view, cands, records, request.n, floor, make_rng(seed, "teacher", "ties")
        )
        if len(chosen) < request.n:
            logger.warning(
                "teacher found %d of %d tasks (pools too small or all capped)",
                len(chosen),
                request.n,
            )
        probes: list[Candidate] = []
        if request.include_eval_probes and self._probe_due and self.config.holdout.probes > 0:
            probes = self._probes(
                view, model, sample, version, band, make_rng(seed, "teacher", "probes")
            )
            if probes:
                self._probe_due = False
                self._steps_at_probe = self._steps
        selected = [
            Candidate(spec=cands[i].spec, kind=cands[i].kind, task_id=cands[i].task_id)
            for i in chosen
        ]
        scored = self._scored_subset(records, chosen, request.n, make_rng(seed, "teacher", "log"))
        for i in chosen:
            self._record(cands[i])
        self._n_proposals += 1
        return Proposal(
            request_id=request.request_id,
            selected=selected,
            scored=scored,
            eval_probes=probes,
            rng_path=f"teacher/{seed:016x}",
        )

    def _record(self, cand: _Cand) -> None:
        spec = cand.spec
        self._count(spec, cand.canon, cand.modules, 1)
        self._window.append((spec.repo_id, spec.family))
        if len(self._window) > self.config.caps.window:
            del self._window[: len(self._window) - self.config.caps.window]

    def _count(self, spec: VariantSpec, canon: str, modules: Sequence[str], sign: int) -> None:
        """Add (``sign=1``) or remove (``-1``) one exposure of ``spec`` from the statistics."""
        tables: list[tuple[dict[str, int], Sequence[str]]] = [
            (self._exposures, [canon]),
            (self._unit_seen, spec.unit_ids),
            (self._repo_seen, [spec.repo_id]),
            (self._module_seen, modules),
        ]
        for table, keys in tables:
            for key in keys:
                value = table.get(key, 0) + sign
                if value > 0:
                    table[key] = value
                else:
                    table.pop(key, None)

    def substituted(self, selected: VariantSpec, delivered: VariantSpec) -> None:
        """Move one exposure from ``selected`` to the task delivered in its place.

        :meth:`propose` counted ``selected`` as exposed; the trainer got ``delivered`` instead, so
        reuse caps, unit/repo/module novelty and the repo/family window follow the delivery.
        """
        sel_canon, del_canon = self._canon(selected), self._canon(delivered)
        if sel_canon is None or del_canon is None or sel_canon == del_canon:
            return
        view = self._view()
        if self._exposures.get(sel_canon, 0) > 0:
            self._count(selected, sel_canon, self._modules(view, selected), -1)
        self._count(delivered, del_canon, self._modules(view, delivered), 1)
        pair = (selected.repo_id, selected.family)
        for i in range(len(self._window) - 1, -1, -1):
            if self._window[i] == pair:
                self._window[i] = (delivered.repo_id, delivered.family)
                break

    def prefetch_targets(
        self, n: int, model: DifficultyModel, rng: np.random.Generator
    ) -> list[VariantSpec]:
        """Unbuilt specs at the frontier ``prefetch.lookahead_steps`` ahead (``docs/07`` §7).

        The ability drift is the slope of the posterior mean over the recorded versions;
        targets are aimed so that they reach the band once the policy has moved by that much.
        Up to ``prefetch.per_repo`` specs per repo x family minus those already ready, filled
        round-robin; never changes exposure state.
        """
        cfg = self.config
        if n <= 0 or cfg.prefetch.per_repo <= 0:
            return []
        version = self._policy_version or ""
        view = self._view()
        band, _ = self._band(model, self._policy_version)
        drift = self._drift() * cfg.prefetch.lookahead_steps / 1000.0
        drift = min(max(drift, -MAX_LOOKAHEAD_DRIFT), MAX_LOOKAHEAD_DRIFT)
        target = (_sigmoid(_logit(band[0]) - drift), _sigmoid(_logit(band[1]) - drift))
        ready = Counter((c.spec.repo_id, c.spec.family) for c in self.context.ready())
        known: dict[str, object] = {}
        for c in [*self.context.ready(), *self.context.archive()]:
            canon = self._canon(c.spec)
            if canon is not None:
                known[canon] = None
        known.update(dict.fromkeys(self._exposures))
        pairs = [(r, f) for r in view.training for f in sorted(view.weights[r])]
        need = {p: max(cfg.prefetch.per_repo - ready[p], 0) for p in pairs}
        pairs = [p for p in pairs if need[p] > 0]
        if not pairs:
            return []
        start = int(rng.integers(0, len(pairs)))
        pairs = pairs[start:] + pairs[:start]
        sample = model.sample(rng)
        seeds: list[tuple[Pool, int]] = []
        per_pair: list[int] = []
        quota = n
        for pair in pairs:
            if quota <= 0:
                break
            pool = view.pools[pair]
            count = min(need[pair], quota)
            quota -= count
            per_pair.append(count)
            for _ in range(2 * count):
                seeds.append((pool, int(rng.integers(0, len(pool.ids)))))
        results = subset_search(seeds, sample, version, target, rng, beam_width=self.beam_width)
        center = 0.5 * (target[0] + target[1])
        out: list[VariantSpec] = []
        pos = 0
        for count in per_pair:
            found: dict[str, tuple[float, VariantSpec]] = {}
            for res in results[pos : pos + 2 * count]:
                if res is None:
                    continue
                spec = res.pool.spec(res.members, res.knobs).model_copy(update={"origin": _ORIGIN})
                if spec.variant_id not in known:
                    found.setdefault(spec.variant_id, (abs(res.p - center), spec))
            pos += 2 * count
            ranked = sorted(found.items(), key=lambda kv: (kv[1][0], kv[0]))
            out.extend(spec for _, (_, spec) in ranked[:count])
        return out[:n]

    def _drift(self) -> float:
        """Ability drift in logits per 1k trainer steps over the recorded versions."""
        pts = self._theta[-THETA_HISTORY:]
        if len(pts) < 2:
            return 0.0
        xs = [p[0] / 1000.0 for p in pts]
        ys = [p[1] for p in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            return 0.0
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx

    def observe(self, results: Sequence[RolloutResult], model: DifficultyModel) -> None:
        """Feed eval-only probe results to the overfitting detector (``docs/07`` §5).

        Exposure is counted when tasks are proposed, so training results need no bookkeeping
        here. Probe tasks are looked up in the context's archive and ready buffer; results of
        unknown tasks are ignored.
        """
        probes = sorted(
            (r for r in results if r.is_eval_only and not r.infra_error),
            key=lambda r: (r.task_id, r.rollout_id),
        )
        if not probes:
            return
        specs = {
            c.task_id: c.spec
            for c in [*self.context.archive(), *self.context.ready()]
            if c.task_id is not None
        }
        plan = self._view().plan
        unit_pred = getattr(model, "predict_units", None)
        cache: dict[tuple[str, str], dict[str, float]] = {}
        for res in probes:
            spec = specs.get(res.task_id)
            if spec is None or not all(plan.is_probe_unit(u, spec.repo_id) for u in spec.unit_ids):
                continue
            key = (spec.variant_id, res.policy_version)
            if callable(unit_pred) and res.units:
                q = cache.get(key)
                if q is None:
                    q = cache[key] = {
                        up.unit_id: up.q_mean for up in unit_pred(spec, res.policy_version)
                    }
                for ru in res.units:
                    if ru.outcome != "error" and ru.unit_id in q:
                        self._detector.add(
                            _logit(q[ru.unit_id]), 1.0 if ru.outcome == "solved" else 0.0
                        )
            elif res.reward is not None:
                pred = model.predict(spec, res.policy_version)
                self._detector.add(_logit(pred.reward_mean), float(res.reward))

    def advance(self, policy_version: str, train_steps: int, model: DifficultyModel) -> None:
        """Record the new version: ability history, gap estimate, probe cadence."""
        self._steps += max(train_steps, 0)
        self._policy_version = policy_version
        ab = self._ability(model, policy_version)
        if ab is not None:
            self._theta.append((self._steps, ab[0], ab[1]))
            self._theta = self._theta[-THETA_HISTORY:]
        adjustment = self._detector.estimate(
            self._steps, self.config.holdout, self.config.novelty.new_repo
        )
        if adjustment is not None:
            logger.info("exploration adjusted: %s", adjustment.reason)
            self._adjustments.append(adjustment)
        if self._steps - self._steps_at_probe >= self.config.holdout.every_steps:
            self._probe_due = True

    def update_settings(self, config: TeacherConfig) -> None:
        """Apply new settings (E-10); exposure and detector state are kept."""
        self.config = config
        self._plan_cache = None

    def state_dict(self) -> dict[str, JsonValue]:
        """JSON-serializable state, including the current settings."""
        return {
            "format": _STATE_FORMAT,
            "config": self.config.model_dump(mode="json"),
            "seed": self.seed,
            "exposures": dict(sorted(self._exposures.items())),
            "unit_seen": dict(sorted(self._unit_seen.items())),
            "repo_seen": dict(sorted(self._repo_seen.items())),
            "module_seen": dict(sorted(self._module_seen.items())),
            "window": [[r, f] for r, f in self._window],
            "n_proposals": self._n_proposals,
            "policy_version": self._policy_version,
            "steps": self._steps,
            "theta": [[s, m, sd] for s, m, sd in self._theta],
            "probe_due": self._probe_due,
            "steps_at_probe": self._steps_at_probe,
            "detector": self._detector.state_dict(),
            "adjustments": [a.model_dump(mode="json") for a in self._adjustments],
        }

    def load_state_dict(self, state: Mapping[str, JsonValue]) -> None:
        """Restore state produced by :meth:`state_dict`.

        Raises:
            ValueError: If the state has another format.
        """
        if state.get("format") != _STATE_FORMAT:
            raise ValueError(f"not a {_STATE_FORMAT} state: {state.get('format')!r}")
        self._reset()
        self.config = TeacherConfig.model_validate(state["config"])
        self.seed = _int(state["seed"])
        self._exposures = _counts(state["exposures"])
        self._unit_seen = _counts(state["unit_seen"])
        self._repo_seen = _counts(state["repo_seen"])
        self._module_seen = _counts(state["module_seen"])
        self._window = [(str(_list(w)[0]), str(_list(w)[1])) for w in _list(state["window"])]
        self._n_proposals = _int(state["n_proposals"])
        pv = state["policy_version"]
        self._policy_version = pv if isinstance(pv, str) else None
        self._steps = _int(state["steps"])
        self._theta = [
            (_int(_list(t)[0]), _float(_list(t)[1]), _float(_list(t)[2]))
            for t in _list(state["theta"])
        ]
        self._probe_due = bool(state["probe_due"])
        self._steps_at_probe = _int(state["steps_at_probe"])
        det = state["detector"]
        if not isinstance(det, dict):
            raise ValueError("invalid teacher state: detector")
        self._detector.load_state_dict(det)
        self._adjustments = [
            ExplorationAdjustedPayload.model_validate(a) for a in _list(state["adjustments"])
        ]
        self._plan_cache = None


def make_teacher(context: TeacherContext, config: TeacherConfig, seed: int) -> BanditTeacher:
    """The default teacher factory of sessions and batch generation (``docs/07``).

    Args:
        context: The session's read-only view of the workspace.
        config: Initial ``teacher:`` settings.
        seed: Teacher seed (holdout split in module mode), derived by the session from its seed.
    """
    return BanditTeacher(context, config, seed=seed)


def _list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError("invalid teacher state: expected a list")
    return value


def _int(value: JsonValue) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("invalid teacher state: expected an integer")
    return value


def _float(value: JsonValue) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError("invalid teacher state: expected a number")
    return float(value)


def _counts(value: JsonValue) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError("invalid teacher state: expected a mapping")
    return {str(k): _int(v) for k, v in value.items()}
