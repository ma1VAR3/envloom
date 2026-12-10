"""Simulated students: seeded learners whose rollouts follow a :class:`~envloom.sim.world.SimWorld`.

A student has a sequence of policy versions. Its true ability for a unit is

``theta(v, repo, skill) = curve(v, repo) + walk(v) + repo_offset(repo) + skill_offset(skill)``

where ``curve`` is one of three learning curves [DEFAULT]:

* :class:`FixedCurve` — the same ability at every version;
* :class:`ScheduledCurve` — a given ability per version index (the last one repeats);
* :class:`TrainingCurve` — learning from training (``docs/13`` §E1): ability grows with the number
  of *mixed-outcome* groups trained on (groups with both successes and failures; zero-variance
  groups carry no GRPO signal), with diminishing returns ``gain * (1 - exp(-E / scale))`` and
  repo-specific transfer ``E_repo = transfer * N_all + (1 - transfer) * N_repo``.

``walk`` is an optional Gaussian random walk per :meth:`SimulatedStudent.advance`
(``docs/06`` §2.3); repo and skill offsets are optional static misspecifications of the scalar
``theta_v``.

Abilities only change on :meth:`~SimulatedStudent.advance`: :meth:`~SimulatedStudent.train`
accumulates experience that the next version absorbs, as checkpoints in a real training run do.
Rollouts may target any earlier version (asynchronous training, D-19).

Every rollout draws from ``make_rng(seed, "sim", name, "rollout", rollout_id)`` and rollout IDs are
sequential, so the same seed and the same call sequence give byte-identical results (``docs/09``).
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from envloom.schemas._base import InfraErrorKind, KnobValue, Probability, Record
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.task import Task
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng
from envloom.sim.family import stub_task_id
from envloom.sim.world import SimWorld

__all__ = [
    "FixedCurve",
    "LearningCurve",
    "ScheduledCurve",
    "SimTarget",
    "SimulatedStudent",
    "StudentConfig",
    "TrainingCurve",
    "VersionTruth",
]

#: What a student can roll out: a variant spec (task ID derived from its stub) or a task record.
SimTarget = VariantSpec | Task

#: Gauss-Hermite nodes used for exact pass probabilities (integral over the rollout effect).
_GH_NODES = 48


class FixedCurve(Record):
    """Constant ability."""

    kind: Literal["fixed"] = "fixed"
    theta: float = 0.0


class ScheduledCurve(Record):
    """Ability of version ``i`` is ``thetas[i]``; versions after the last keep the last value."""

    kind: Literal["scheduled"] = "scheduled"
    thetas: list[float] = Field(min_length=1)


class TrainingCurve(Record):
    """Ability grows with trained mixed-outcome groups, with diminishing returns and transfer."""

    kind: Literal["training"] = "training"
    theta0: float = -0.5
    gain: float = Field(default=2.0, ge=0.0)
    """Asymptotic ability gain."""
    scale: float = Field(default=200.0, gt=0.0)
    """Experience (in mixed groups) for ``1 - 1/e`` of the gain."""
    transfer: Probability = 0.5
    """Share of experience that transfers to other repositories (1: fully global)."""
    signal: Literal["mixed", "variance"] = "mixed"
    """``mixed``: a group counts 1 if its rewards differ; ``variance``: ``4 * var(rewards)``."""


LearningCurve = Annotated[FixedCurve | ScheduledCurve | TrainingCurve, Field(discriminator="kind")]


class StudentConfig(Record):
    """A simulated student."""

    seed: int = Field(default=0, ge=0)
    name: str = Field(default="sim", pattern=r"^[a-z0-9][a-z0-9_-]*$")
    """Prefix of policy versions (``<name>-v<i>``), rollout IDs and group IDs."""
    curve: LearningCurve = Field(default_factory=FixedCurve)
    walk_sd: float = Field(default=0.0, ge=0.0)
    """Standard deviation of the random-walk step added at each :meth:`SimulatedStudent.advance`."""
    repo_sd: float = Field(default=0.0, ge=0.0)
    """Static per-repo ability offsets (misspecification of a scalar ``theta_v``)."""
    skill_sd: float = Field(default=0.0, ge=0.0)
    """Static per-skill offsets when the world has ``misspec.n_skills > 1``."""
    reward_mode: Literal["binary", "fraction"] = "binary"
    infra_error_rate: Probability = 0.0
    infra_error_kind: InfraErrorKind = "sandbox_lost"


class VersionTruth(Record):
    """True state of one policy version (for recovery metrics)."""

    policy_version: str
    index: int
    walk: float
    experience_all: float
    """Mixed groups trained on before this version (all repos)."""
    experience_by_repo: dict[str, float]


@dataclass(frozen=True, slots=True)
class _Resolved:
    task_id: str
    variant_id: str
    repo_id: str
    unit_ids: tuple[str, ...]
    knobs: Mapping[str, KnobValue]


class SimulatedStudent:
    """A seeded learner producing :class:`~envloom.schemas.RolloutResult` records.

    Args:
        world: The synthetic world whose units the student attempts.
        config: Student settings (defaults: fixed ability 0).
    """

    def __init__(self, world: SimWorld, config: StudentConfig | None = None) -> None:
        self.world = world
        self.config = config or StudentConfig()
        self._versions: list[VersionTruth] = [
            VersionTruth(
                policy_version=self._version_name(0),
                index=0,
                walk=0.0,
                experience_all=0.0,
                experience_by_repo={},
            )
        ]
        self._by_name = {self._versions[0].policy_version: self._versions[0]}
        self._pending_all = 0.0
        self._pending_repo: dict[str, float] = defaultdict(float)
        self._rollout_seq = 0
        self._group_seq = 0
        self._gh = np.polynomial.hermite_e.hermegauss(_GH_NODES)

    # --- versions ---
    def _version_name(self, index: int) -> str:
        return f"{self.config.name}-v{index}"

    @property
    def policy_version(self) -> str:
        """The current policy version."""
        return self._versions[-1].policy_version

    @property
    def versions(self) -> list[VersionTruth]:
        """All versions so far, oldest first."""
        return list(self._versions)

    def version(self, policy_version: str | None = None) -> VersionTruth:
        """True state of a version (current if ``None``)."""
        if policy_version is None:
            return self._versions[-1]
        try:
            return self._by_name[policy_version]
        except KeyError:
            raise KeyError(f"{policy_version!r} is not a version of this student") from None

    def advance(self) -> str:
        """Start a new policy version that absorbs the experience trained so far; returns it."""
        prev = self._versions[-1]
        index = prev.index + 1
        step = 0.0
        if self.config.walk_sd > 0.0:
            rng = make_rng(self.config.seed, "sim", self.config.name, "walk", str(index))
            step = self.config.walk_sd * float(rng.standard_normal())
        by_repo = dict(prev.experience_by_repo)
        for repo_id, amount in sorted(self._pending_repo.items()):
            by_repo[repo_id] = by_repo.get(repo_id, 0.0) + amount
        state = VersionTruth(
            policy_version=self._version_name(index),
            index=index,
            walk=prev.walk + step,
            experience_all=prev.experience_all + self._pending_all,
            experience_by_repo=dict(sorted(by_repo.items())),
        )
        self._pending_all = 0.0
        self._pending_repo.clear()
        self._versions.append(state)
        self._by_name[state.policy_version] = state
        return state.policy_version

    # --- ground truth ---
    def _offset(self, kind: str, key: str, sd: float) -> float:
        if sd == 0.0:
            return 0.0
        rng = make_rng(self.config.seed, "sim", self.config.name, kind, key)
        return sd * float(rng.standard_normal())

    def _curve(self, state: VersionTruth, repo_id: str | None) -> float:
        curve = self.config.curve
        if isinstance(curve, FixedCurve):
            return curve.theta
        if isinstance(curve, ScheduledCurve):
            return curve.thetas[min(state.index, len(curve.thetas) - 1)]
        own = state.experience_by_repo.get(repo_id, 0.0) if repo_id is not None else 0.0
        exp = curve.transfer * state.experience_all + (1.0 - curve.transfer) * own
        return curve.theta0 + curve.gain * (1.0 - math.exp(-exp / curve.scale))

    def true_theta(
        self,
        policy_version: str | None = None,
        repo_id: str | None = None,
        *,
        skill: int = 0,
    ) -> float:
        """True ability for a version (current if ``None``), repository and skill.

        ``repo_id=None`` gives the mean over the world's repositories, the natural target of the
        difficulty model's scalar ``theta_v``.
        """
        state = self.version(policy_version)
        if repo_id is None:
            values = [
                self.true_theta(state.policy_version, r, skill=skill) for r in self.world.repo_ids
            ]
            return float(np.mean(values))
        return (
            self._curve(state, repo_id)
            + state.walk
            + self._offset("repo", repo_id, self.config.repo_sd)
            + self._offset("skill", str(skill), self.config.skill_sd)
        )

    # --- targets ---
    def _resolve(self, target: SimTarget) -> _Resolved:
        if isinstance(target, VariantSpec):
            return _Resolved(
                task_id=stub_task_id(target),
                variant_id=target.variant_id,
                repo_id=target.repo_id,
                unit_ids=tuple(target.unit_ids),
                knobs=dict(target.knobs),
            )
        if not target.units:
            raise ValueError(f"task {target.task_id} has no units")
        repo_id = self.world.unit(target.units[0]).repo_id
        return _Resolved(
            task_id=target.task_id,
            variant_id=target.variant_id,
            repo_id=repo_id,
            unit_ids=tuple(target.units),
            knobs=dict(target.knobs),
        )

    def _logits(self, t: _Resolved, state: VersionTruth) -> tuple[np.ndarray, float]:
        thetas = [
            self.true_theta(state.policy_version, t.repo_id, skill=self.world.unit_truth(u).skill)
            for u in t.unit_ids
        ]
        logits = self.world.unit_logits(t.unit_ids, t.knobs, t.variant_id, thetas)
        return logits, float(np.mean(thetas))

    def _success_given_eta(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-node unit success probabilities ``[node, unit]`` and normalized node weights."""
        nodes, weights = self._gh
        z = logits[None, :] + self.world.config.sigma_eta * nodes[:, None]
        return 1.0 / (1.0 + np.exp(-z)), weights / math.sqrt(2.0 * math.pi)

    def unit_success_probability(
        self, target: SimTarget, policy_version: str | None = None
    ) -> dict[str, float]:
        """True marginal success probability of each unit in ``target`` (``eta`` integrated out)."""
        t = self._resolve(target)
        logits, _ = self._logits(t, self.version(policy_version))
        q, w = self._success_given_eta(logits)
        marg = w @ q
        return {u: float(p) for u, p in zip(t.unit_ids, marg, strict=True)}

    def pass_probability(self, target: SimTarget, policy_version: str | None = None) -> float:
        """True expected reward of ``target`` under the student's reward mode.

        ``binary``: ``P(no regression) * E_eta[prod_u q_u(eta)]`` (``docs/06`` §2.2), ignoring
        infra errors. ``fraction``: the mean unit marginal (regression penalty 0, ``docs/05``).
        """
        t = self._resolve(target)
        logits, theta = self._logits(t, self.version(policy_version))
        q, w = self._success_given_eta(logits)
        if self.config.reward_mode == "fraction":
            return float(np.mean(w @ q))
        p_all = float(w @ np.prod(q, axis=1))
        return p_all * self.world.no_regression_probability(len(t.unit_ids), t.knobs, theta)

    # --- rollouts ---
    def rollouts(
        self,
        target: SimTarget,
        n: int = 1,
        *,
        policy_version: str | None = None,
        group_id: str | None = None,
        is_eval_only: bool = False,
    ) -> list[RolloutResult]:
        """Roll out ``target`` ``n`` times as one group (GRPO group of size ``n``).

        Args:
            target: A synthetic variant spec or a materialized synthetic task.
            n: Number of rollouts.
            policy_version: Version that produces the rollouts (current if ``None``).
            group_id: Group ID; ``<name>-g<seq>`` if ``None``.
            is_eval_only: Mark the rollouts as held-out probes (never trained on).

        Returns:
            One result per rollout with per-unit outcomes, regressions and reward, as a real
            ``units.json``-backed report would carry them.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        t = self._resolve(target)
        state = self.version(policy_version)
        logits, theta = self._logits(t, state)
        p_clean = self.world.no_regression_probability(len(t.unit_ids), t.knobs, theta)
        if group_id is None:
            group_id = f"{self.config.name}-g{self._group_seq:09d}"
            self._group_seq += 1
        return [
            self._one(t, state.policy_version, logits, p_clean, group_id, is_eval_only)
            for _ in range(n)
        ]

    def _one(
        self,
        t: _Resolved,
        policy_version: str,
        logits: np.ndarray,
        p_clean: float,
        group_id: str,
        is_eval_only: bool,
    ) -> RolloutResult:
        rollout_id = f"{self.config.name}-r{self._rollout_seq:09d}"
        self._rollout_seq += 1
        rng = make_rng(self.config.seed, "sim", self.config.name, "rollout", rollout_id)
        # Fixed draw order: infra, eta, one uniform per unit, regression, extra regressions.
        infra = float(rng.random()) < self.config.infra_error_rate
        eta = self.world.config.sigma_eta * float(rng.standard_normal())
        u = rng.random(len(t.unit_ids))
        regressed = float(rng.random()) >= p_clean
        extra = int(rng.poisson(self.world.config.regression.extra_mean))
        common = {
            "task_id": t.task_id,
            "policy_version": policy_version,
            "rollout_id": rollout_id,
            "group_id": group_id,
            "is_eval_only": is_eval_only,
            "worker_id": self.config.name,
        }
        if infra:
            return RolloutResult(
                **common,
                reward=0.0,
                units=[RolloutUnit(unit_id=uid, outcome="error") for uid in t.unit_ids],
                infra_error=True,
                infra_error_kind=self.config.infra_error_kind,
            )
        q = 1.0 / (1.0 + np.exp(-(logits + eta)))
        solved = u < q
        regressions = 1 + extra if regressed else 0
        if self.config.reward_mode == "fraction":
            reward = float(np.mean(solved))
        else:
            reward = 1.0 if bool(np.all(solved)) and regressions == 0 else 0.0
        units = [
            RolloutUnit(unit_id=uid, outcome="solved" if ok else "unsolved")
            for uid, ok in zip(t.unit_ids, solved.tolist(), strict=True)
        ]
        return RolloutResult(**common, reward=reward, units=units, regressions=regressions)

    def run(
        self,
        targets: Sequence[SimTarget],
        group_size: int = 8,
        *,
        policy_version: str | None = None,
        is_eval_only: bool = False,
    ) -> list[RolloutResult]:
        """:meth:`rollouts` for each target in order (one group each), concatenated."""
        out: list[RolloutResult] = []
        for target in targets:
            out.extend(
                self.rollouts(
                    target, group_size, policy_version=policy_version, is_eval_only=is_eval_only
                )
            )
        return out

    # --- training ---
    def train(self, results: Sequence[RolloutResult]) -> float:
        """Train on rollout groups; the experience takes effect at the next :meth:`advance`.

        Groups are keyed by ``group_id`` (a rollout without one is its own group). Infra errors and
        eval-only rollouts are ignored. Returns the experience added (mixed groups, or the
        variance-weighted count for ``signal="variance"``).
        """
        groups: dict[str, list[RolloutResult]] = defaultdict(list)
        for r in results:
            if r.infra_error or r.is_eval_only or r.reward is None or not r.units:
                continue
            groups[r.group_id or f"rollout:{r.rollout_id}"].append(r)
        curve = self.config.curve
        signal = curve.signal if isinstance(curve, TrainingCurve) else "mixed"
        added = 0.0
        for key in sorted(groups):
            members = groups[key]
            rewards = np.array([float(r.reward or 0.0) for r in members])
            if signal == "mixed":
                weight = 1.0 if len(set(rewards.tolist())) > 1 else 0.0
            else:
                weight = min(1.0, 4.0 * float(np.var(rewards)))
            if weight == 0.0:
                continue
            repo_id = self.world.unit(members[0].units[0].unit_id).repo_id
            self._pending_all += weight
            self._pending_repo[repo_id] += weight
            added += weight
        return added
