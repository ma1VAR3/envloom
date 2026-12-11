"""A stub teacher loop on a synthetic workspace (``docs/14`` Phase 2 exit, ``docs/13`` §E1).

This is **not** the Phase 3 teacher (``docs/07``: scoring, novelty, caps, subset search, prefetch).
It is the smallest loop that uses the difficulty model the way a teacher will, so the model API
is exercised end to end, and it doubles as a baseline strategy for simulations:

1. candidates: random variant specs from the workspace's pools (``Workspace.sample_specs``);
2. ``strategy="band"``: one posterior draw per proposal (``model.sample(rng)``, Thompson
   sampling shared by all candidates, ``docs/06`` §3); keep candidates whose sampled pass
   probability lies in ``teacher.band``; if too few, fill with the candidates closest to the
   band. ``strategy="uniform"``: the first candidates (uniform random sampling);
3. simulated group rollouts (:class:`~envloom.sim.SimulatedStudent`), ``model.observe``,
   ``student.train``, then a new policy version on both sides (``advance``).

At equal rollout budget, :class:`CurriculumStats` compares the share of zero-variance groups
(all rollouts of a group pass or all fail: no GRPO signal) and the student's true ability gain.
"""

import time
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from envloom.difficulty.irt import IrtModel
from envloom.schemas._base import Record
from envloom.schemas.variant import VariantSpec
from envloom.seeding import make_rng
from envloom.sim.family import MAX_UNITS, stub_task_id
from envloom.sim.student import SimulatedStudent
from envloom.sim.world import SYNTHETIC_FAMILY
from envloom.workspace.core import Workspace

__all__ = ["CurriculumConfig", "CurriculumStats", "Strategy", "band_select", "run_curriculum"]

#: Proposal strategies of the stub loop.
Strategy = Literal["band", "uniform"]


class CurriculumConfig(Record):
    """Settings of :func:`run_curriculum`."""

    steps: int = Field(default=30, ge=1)
    """Proposals (one trainer step and one new policy version each)."""
    groups_per_step: int = Field(default=16, ge=1)
    group_size: int | None = Field(default=None, ge=1)
    """Rollouts per group (default: ``teacher.group_size``)."""
    candidates_per_slot: int = Field(default=8, ge=1)
    unit_counts: list[int] = Field(default_factory=lambda: list(range(1, MAX_UNITS + 1)))
    pool_per_repo_and_size: int = Field(default=40, ge=1)
    steps_per_version: int = Field(default=1, ge=0)
    seed: int = Field(default=0, ge=0)


class CurriculumStats(Record):
    """Outcome of one :func:`run_curriculum` run."""

    strategy: Strategy
    groups: int
    rollouts: int
    zero_variance_share: float
    all_fail_share: float
    all_pass_share: float
    mean_true_pass: float
    """Mean true pass probability of the proposed tasks (for the version that ran them)."""
    true_in_band_share: float
    """Share of proposed tasks whose true pass probability lies in the band."""
    theta_start: float
    theta_end: float
    """True ability (mean over repos) of the first and the last policy version."""
    seconds: float


def band_select(
    candidates: Sequence[VariantSpec],
    sampled_p: Sequence[float],
    k: int,
    band: tuple[float, float],
) -> list[VariantSpec]:
    """Up to ``k`` candidates whose sampled pass probability is in ``band``, in candidate order.

    If fewer are in the band, the rest are the candidates closest to it (ties: candidate order).
    """
    lo, hi = band
    inside = [i for i, p in enumerate(sampled_p) if lo <= p <= hi]
    chosen = inside[:k]
    if len(chosen) < k:
        taken = set(chosen)
        rest = sorted(
            (i for i in range(len(candidates)) if i not in taken),
            key=lambda i: (max(lo - sampled_p[i], sampled_p[i] - hi, 0.0), i),
        )
        chosen += rest[: k - len(chosen)]
    return [candidates[i] for i in chosen]


def _candidate_pool(ws: Workspace, cfg: CurriculumConfig) -> list[VariantSpec]:
    pool: dict[str, VariantSpec] = {}
    for repo in ws.catalog.list_repos(status="accepted"):
        if repo.holdout:
            continue
        for k in cfg.unit_counts:
            for spec in ws.sample_specs(
                SYNTHETIC_FAMILY,
                repo.repo_id,
                n=cfg.pool_per_repo_and_size,
                units_per_task=k,
                seed=cfg.seed,
            ):
                pool[spec.variant_id] = spec
    return [pool[v] for v in sorted(pool)]


def run_curriculum(
    ws: Workspace,
    student: SimulatedStudent,
    strategy: Strategy,
    config: CurriculumConfig | None = None,
    *,
    model: IrtModel | None = None,
) -> CurriculumStats:
    """Run the stub teacher loop (see the module docstring) and summarize it.

    Args:
        ws: A synthetic workspace (:func:`envloom.sim.create_synthetic_workspace`).
        student: The simulated student; it is trained and advanced in place.
        strategy: ``"band"`` (model-guided) or ``"uniform"``.
        config: Loop settings.
        model: Difficulty model for ``"band"`` (default: ``ws.difficulty_model()``). The model
            also learns under ``"uniform"`` when given.
    """
    cfg = config or CurriculumConfig()
    started = time.perf_counter()
    group_size = cfg.group_size or ws.config.teacher.group_size
    band = ws.config.teacher.band
    if model is None and strategy == "band":
        model = ws.difficulty_model(seed=cfg.seed, publish_events=False)
    pool = _candidate_pool(ws, cfg)
    n_cand = min(len(pool), cfg.groups_per_step * cfg.candidates_per_slot)
    if model is not None:
        model.advance(student.policy_version, 0, new_chain=True)
    theta_start = student.true_theta()
    zero = fail = passed = in_band = groups = rollouts = 0
    true_p_sum = 0.0
    for step in range(cfg.steps):
        rng = make_rng(cfg.seed, "sim", "curriculum", strategy, str(step))
        order = rng.permutation(len(pool))[:n_cand].tolist()
        candidates = [pool[i] for i in order]
        version = student.policy_version
        if strategy == "band":
            assert model is not None
            draw = model.sample(rng)
            sampled = [draw.pass_probability(s, version) for s in candidates]
            chosen = band_select(candidates, sampled, cfg.groups_per_step, band)
        else:
            chosen = candidates[: cfg.groups_per_step]
        results = student.run(chosen, group_size)
        for spec in chosen:
            p_true = student.pass_probability(spec, version)
            true_p_sum += p_true
            in_band += band[0] <= p_true <= band[1]
        for i in range(0, len(results), group_size):
            rewards = {r.reward for r in results[i : i + group_size]}
            if len(rewards) == 1:
                zero += 1
                fail += rewards == {0.0}
                passed += rewards == {1.0}
            groups += 1
        rollouts += len(results)
        if model is not None:
            model.observe(results, {stub_task_id(s): s for s in chosen})
        student.train(results)
        new_version = student.advance()
        if model is not None:
            model.advance(new_version, cfg.steps_per_version)
    return CurriculumStats(
        strategy=strategy,
        groups=groups,
        rollouts=rollouts,
        zero_variance_share=zero / groups,
        all_fail_share=fail / groups,
        all_pass_share=passed / groups,
        mean_true_pass=true_p_sum / groups,
        true_in_band_share=in_band / groups,
        theta_start=theta_start,
        theta_end=student.true_theta(),
        seconds=time.perf_counter() - started,
    )
