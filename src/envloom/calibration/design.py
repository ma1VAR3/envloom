"""Which variants a calibration run measures (``docs/07`` §9, ``docs/13`` §2).

A :class:`CalibrationDesign` turns a :class:`CalibrationPlan` into variant specs. The default,
:class:`AnchorDesign`, is deterministic: anchors are spread round-robin over every
(accepted repo, eligible family) pair and cycle through ``plan.sizes`` units per task, so a small
run already covers repos, families and difficulty levels. A teacher-backed design (choosing
anchors near the frontier of the current estimate) plugs in through the same protocol.
"""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import Field

from envloom.errors import ConfigError, EnvloomError
from envloom.families.registry import list_families
from envloom.schemas._base import VersionedRecord
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed

if TYPE_CHECKING:
    from envloom.workspace.core import Workspace

__all__ = ["AnchorDesign", "CalibrationDesign", "CalibrationPlan", "calibration_pairs"]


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
