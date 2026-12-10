"""Private ground-truth generator for difficulty-model tests (not the public ``envloom.sim``).

It samples a world from the same generative model as ``irt_v1`` (docs/06 §2): unit difficulties
from features plus repo offsets, abilities per policy version, knob and load effects, per-task
residuals, a rollout effect and occasional regressions, then simulates rollouts.
"""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from envloom.difficulty.info import FamilyMeta, StaticUnitInfo
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.variant import VariantSpec

FAMILY = "bugfix"
OPS = ("arith", "compare", "boolean")
OP_EFFECT = {"arith": 0.0, "compare": 0.6, "boolean": -0.5}
SIZE_WEIGHT = 0.5
BIAS = -0.8
HINT_EFFECT = 0.4  # per hint level, makes tasks easier (harder_down)
LOAD = 0.3
TASK_SD = 0.3
ROLLOUT_SD = 1.0
UNIT_NOISE_SD = 0.6
REPO_SD = 0.7
P_REGRESSION = 0.03


def _hex(*parts: object, n: int) -> str:
    return hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:n]


@dataclass
class World:
    """Ground truth of a simulated workspace."""

    seed: int
    units: dict[str, list[str]]  # repo -> unit ids
    b: dict[str, float]
    features: dict[str, dict[str, float | int | str | bool]]
    repo_offset: dict[str, float]
    theta: dict[str, float] = field(default_factory=dict)
    task_c: dict[str, float] = field(default_factory=dict)

    @property
    def info(self) -> StaticUnitInfo:
        meta = FamilyMeta(
            composition="all",
            knob_directions={"hint_level": "harder_down"},
        )
        return StaticUnitInfo(self.features, {FAMILY: meta})

    def all_units(self) -> list[str]:
        return [u for repo in sorted(self.units) for u in self.units[repo]]


def make_world(
    seed: int, n_repos: int = 3, units_per_repo: int = 40, repo_prefix: str = "r"
) -> World:
    rng = np.random.default_rng(seed)
    units: dict[str, list[str]] = {}
    b: dict[str, float] = {}
    feats: dict[str, dict[str, float | int | str | bool]] = {}
    offsets: dict[str, float] = {}
    for r in range(n_repos):
        repo = f"{repo_prefix}-{_hex(seed, repo_prefix, r, n=8)}"
        offsets[repo] = float(rng.normal(0.0, REPO_SD))
        units[repo] = []
        for i in range(units_per_repo):
            uid = f"u-{_hex(seed, repo, i, n=12)}"
            size = int(rng.integers(3, 200))
            op = OPS[int(rng.integers(0, len(OPS)))]
            feats[uid] = {"size": size, "op": op}
            mean = BIAS + SIZE_WEIGHT * math.log1p(size) + OP_EFFECT[op] + offsets[repo]
            b[uid] = float(mean + rng.normal(0.0, UNIT_NOISE_SD))
            units[repo].append(uid)
    return World(seed, units, b, feats, offsets)


def make_spec(world: World, repo: str, unit_ids: Sequence[str], hint: int = 0) -> VariantSpec:
    return VariantSpec.create(
        repo_id=repo,
        repo_asset_version="ra-" + _hex(repo, n=12),
        family=FAMILY,
        family_version="1",
        unit_ids=unit_ids,
        knobs={"hint_level": hint},
    )


def task_id(spec: VariantSpec) -> str:
    return "t-" + _hex(spec.variant_id, n=16)


def random_specs(
    world: World,
    n: int,
    rng: np.random.Generator,
    max_units: int = 5,
    repos: Sequence[str] | None = None,
    units: dict[str, list[str]] | None = None,
) -> list[VariantSpec]:
    pool = units or world.units
    repo_list = sorted(repos or pool)
    specs = []
    for _ in range(n):
        repo = repo_list[int(rng.integers(0, len(repo_list)))]
        k = int(rng.integers(1, max_units + 1))
        chosen = rng.choice(pool[repo], size=min(k, len(pool[repo])), replace=False)
        hint = int(rng.integers(0, 3))
        specs.append(make_spec(world, repo, [str(u) for u in chosen], hint))
    return specs


def true_logits(
    world: World, spec: VariantSpec, version: str
) -> "np.ndarray[tuple[int], np.dtype[np.float64]]":
    c = world.task_c.setdefault(
        spec.variant_id,
        float(
            np.random.default_rng(int(_hex(world.seed, spec.variant_id, n=8), 16)).normal(
                0, TASK_SD
            )
        ),
    )
    n = len(spec.unit_ids)
    hint = float(spec.knobs.get("hint_level", 0))
    base = world.theta[version] + HINT_EFFECT * hint - LOAD * math.log(n) + c
    return np.array([base - world.b[u] for u in spec.unit_ids])


def true_pass_probability(
    world: World, spec: VariantSpec, version: str, n_mc: int = 20000
) -> float:
    rng = np.random.default_rng(1234)
    z = true_logits(world, spec, version)
    eta = rng.normal(0.0, ROLLOUT_SD, size=n_mc)
    q = 1.0 / (1.0 + np.exp(-(z[None, :] + eta[:, None])))
    return float(np.prod(q, axis=1).mean() * (1.0 - P_REGRESSION))


def simulate(
    world: World,
    specs: Sequence[VariantSpec],
    version: str,
    rollouts: int,
    rng: np.random.Generator,
    infra_error_rate: float = 0.0,
) -> list[RolloutResult]:
    results: list[RolloutResult] = []
    for spec in specs:
        z = true_logits(world, spec, version)
        for j in range(rollouts):
            eta = rng.normal(0.0, ROLLOUT_SD)
            solved = rng.random(len(z)) < 1.0 / (1.0 + np.exp(-(z + eta)))
            regressions = int(rng.random() < P_REGRESSION)
            infra = bool(rng.random() < infra_error_rate)
            ok = bool(solved.all()) and regressions == 0
            results.append(
                RolloutResult(
                    task_id=task_id(spec),
                    policy_version=version,
                    rollout_id=f"{version}-{spec.variant_id}-{j}-{len(results)}",
                    reward=None if infra else float(ok),
                    units=[
                        RolloutUnit(unit_id=u, outcome="solved" if s else "unsolved")
                        for u, s in zip(spec.unit_ids, solved, strict=True)
                    ],
                    regressions=regressions,
                    infra_error=infra,
                    infra_error_kind="sandbox_lost" if infra else None,
                )
            )
    return results


def spec_map(specs: Sequence[VariantSpec]) -> dict[str, VariantSpec]:
    return {task_id(s): s for s in specs}


def pass_outcome(result: RolloutResult) -> float:
    return float(all(u.outcome == "solved" for u in result.units) and result.regressions == 0)
