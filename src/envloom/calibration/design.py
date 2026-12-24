"""Which variants a calibration run measures (``docs/07`` §9, ``docs/13`` §2).

A :class:`CalibrationDesign` turns a :class:`CalibrationPlan` into variant specs. The default,
:class:`AnchorDesign`, is deterministic: anchors are spread round-robin over every
(accepted repo, eligible family) pair and cycle through ``plan.sizes`` units per task, so a small
run already covers repos, families and difficulty levels. :class:`TeacherDesign` asks the teacher
(``docs/07``) for anchors at the frontier of the current estimate, for the presets
``frontier_eval`` and ``sft_harvest``.
"""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import Field

from envloom.errors import ConfigError, EnvloomError
from envloom.families.registry import list_families
from envloom.schemas._base import VersionedRecord
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed, make_rng

if TYPE_CHECKING:
    from envloom.teacher.base import TeacherFactory
    from envloom.workspace.core import Workspace

__all__ = [
    "AnchorDesign",
    "CalibrationDesign",
    "CalibrationPlan",
    "TeacherDesign",
    "calibration_pairs",
    "default_design",
]


class CalibrationPlan(VersionedRecord):
    """A calibration run's parameters; stored at ``calibrations/<run_id>/plan.json``."""

    run_id: str = Field(pattern=r"^c-[0-9A-Z]{26}$")
    profile_id: str
    policy_version: str
    """Version under which the run's rollouts are recorded (one offline chain per profile)."""
    preset: str | None = None
    n_tasks: int = Field(ge=1)
    rollouts_per_task: int = Field(ge=1)
    sizes: list[int] = Field(min_length=1)
    families: list[str] | None = None
    repo_ids: list[str] | None = None
    budget_usd: float | None = Field(default=None, ge=0.0)
    seed: int = Field(ge=0)


@runtime_checkable
class CalibrationDesign(Protocol):
    """Chooses the variant specs of a calibration run (the teacher integration point)."""

    def select(self, ws: "Workspace", plan: CalibrationPlan) -> list[VariantSpec]:
        """Return up to ``plan.n_tasks`` distinct specs, deterministically for the plan's seed."""
        ...


def calibration_pairs(ws: "Workspace", plan: CalibrationPlan) -> list[tuple[str, str]]:
    """(repo, family) pairs a run may use: accepted repos x enabled, eligible families."""
    repos = (
        [ws.catalog.get_repo(r) for r in plan.repo_ids]
        if plan.repo_ids is not None
        else ws.catalog.list_repos(status="accepted")
    )
    installed = set(list_families())
    wanted = sorted(plan.families) if plan.families is not None else sorted(ws.config.families)
    pairs = []
    for repo in sorted(repos, key=lambda r: r.repo_id):
        verdicts = ws.eligibility(repo.repo_id)
        for family in wanted:
            if family not in installed:
                continue
            ok, _ = verdicts.get(family, (False, "not configured"))
            if ok:
                pairs.append((repo.repo_id, family))
    return pairs


class AnchorDesign:
    """Round-robin anchors over (repo, family) pairs with cycling sizes (module docstring).

    Anchor ``i`` uses pair ``i mod P`` and size ``sizes[(i div P) mod len(sizes)]``; when a pool
    is too small for that size, smaller sizes are tried. Specs come from
    :meth:`Workspace.sample_specs` with a seed derived from ``(plan.seed, "calibrate", i)``.
    Supports the presets ``None`` and ``"anchors"``.
    """

    presets = frozenset({"anchors"})

    def select(self, ws: "Workspace", plan: CalibrationPlan) -> list[VariantSpec]:
        """Spread ``plan.n_tasks`` anchors over the eligible pairs (see class docstring)."""
        if plan.preset is not None and plan.preset not in self.presets:
            raise ConfigError(
                f"calibration preset {plan.preset!r} needs a design that supports it "
                f"(the built-in AnchorDesign supports: {sorted(self.presets)})"
            )
        pairs = calibration_pairs(ws, plan)
        if not pairs:
            raise EnvloomError(
                "no (repo, family) pair to calibrate on: accept repositories and build assets"
            )
        chosen: dict[str, VariantSpec] = {}
        exhausted: set[tuple[str, str]] = set()
        i = 0
        # Each pair can fail to yield a new spec; stop once every pair is exhausted.
        while len(chosen) < plan.n_tasks and len(exhausted) < len(pairs):
            repo_id, family = pairs[i % len(pairs)]
            size = plan.sizes[(i // len(pairs)) % len(plan.sizes)]
            spec = self._one(ws, plan, repo_id, family, size, i, set(chosen))
            if spec is None:
                exhausted.add((repo_id, family))
            else:
                chosen[spec.variant_id] = spec
            i += 1
            if i > plan.n_tasks * 20:
                break
        return list(chosen.values())

    @staticmethod
    def _one(
        ws: "Workspace",
        plan: CalibrationPlan,
        repo_id: str,
        family: str,
        size: int,
        index: int,
        taken: set[str],
    ) -> VariantSpec | None:
        seed = derive_seed(plan.seed, "calibrate", str(index))
        for k in range(size, 0, -1):
            try:
                specs = ws.sample_specs(family, repo_id, n=3, units_per_task=k, seed=seed)
            except EnvloomError:
                continue
            fresh = [s for s in specs if s.variant_id not in taken]
            if fresh:
                return fresh[0]
        return None


class TeacherDesign:
    """Anchors chosen by the teacher at the profile's current frontier (``docs/07`` §2, §9).

    Builds a one-off teacher over every (accepted repo, eligible family) pair the plan allows,
    with the preset as its ``objective`` (``frontier_eval``: most informative tasks around
    p = 0.5; ``sft_harvest``: band (0.3, 0.9)), no holdout probes, and a fresh difficulty model
    whose ability prior is the profile's latest calibration (else the population prior). One
    proposal of ``plan.n_tasks`` is the design. Deterministic for the plan's seed.

    Args:
        teacher: Teacher factory (default :func:`envloom.teacher.make_teacher`).
    """

    presets = frozenset({"frontier_eval", "sft_harvest"})

    def __init__(self, teacher: "TeacherFactory | None" = None) -> None:
        self._teacher = teacher

    def select(self, ws: "Workspace", plan: CalibrationPlan) -> list[VariantSpec]:
        """Ask the teacher for ``plan.n_tasks`` specs (see the class docstring)."""
        from envloom.session.context import WorkspaceTeacherContext, build_manifest
        from envloom.teacher import Candidate, ProposalRequest, make_teacher

        if plan.preset not in self.presets:
            raise ConfigError(
                f"TeacherDesign supports the presets {sorted(self.presets)}, not {plan.preset!r}"
            )
        pairs = calibration_pairs(ws, plan)
        if not pairs:
            raise EnvloomError(
                "no (repo, family) pair to calibrate on: accept repositories and build assets"
            )
        allowed: dict[str, list[str]] = {}
        for repo_id, family in pairs:
            allowed.setdefault(repo_id, []).append(family)
        # Fresh variants only (empty archive): anchors measure the frontier, not old tasks.
        manifest = build_manifest(ws, list).model_copy(
            update={
                "training_repos": sorted(allowed),
                "holdout_repos": [],
                "eligible": {r: sorted(f) for r, f in sorted(allowed.items())},
            }
        )
        cfg = ws.config.teacher.model_copy(
            update={
                "objective": plan.preset,
                "holdout": ws.config.teacher.holdout.model_copy(update={"probes": 0}),
                "families_mix": dict.fromkeys(sorted({f for _, f in pairs}), 1.0),
            }
        )
        empty: list[Candidate] = []
        context = WorkspaceTeacherContext(
            ws, manifest, teacher_config=lambda: cfg, archive=lambda: empty, ready=lambda: empty
        )
        factory = self._teacher or make_teacher
        teacher = factory(context, cfg, derive_seed(plan.seed, "calibrate", "teacher"))
        model = ws.difficulty_model(
            seed=derive_seed(plan.seed, "calibrate", "design"), publish_events=False
        )
        latest = ws.calibrated_ability(plan.profile_id)
        prior = latest.prior() if latest is not None else None
        model.advance(
            plan.policy_version,
            0,
            new_chain=True,
            prior_mean=prior[0] if prior else None,
            prior_sd=prior[1] if prior else None,
        )
        request = ProposalRequest(
            request_id="calibrate",
            n=plan.n_tasks,
            policy_version=plan.policy_version,
            include_eval_probes=False,
        )
        proposal = teacher.propose(request, model, make_rng(plan.seed, "calibrate", "propose"))
        return [c.spec for c in proposal.selected]


def default_design(preset: str | None) -> CalibrationDesign:
    """The built-in design for a preset: :class:`TeacherDesign` for its presets, else anchors."""
    if preset is not None and preset in TeacherDesign.presets:
        return TeacherDesign()
    return AnchorDesign()
