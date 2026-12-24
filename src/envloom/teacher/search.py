"""Model-guided subset search over validated units (``docs/07`` §6, ``docs/04`` §6).

From a seed unit, a local search moves a draft variant towards the band under one posterior draw:

* too easy (``p > band``): add one of :data:`ADD_TRIALS` randomly drawn compatible units, or move
  a knob one step in its *harder* direction;
* too hard (``p < band``): drop a unit, or move a knob one step in its *easier* direction;
* inside the band: stop.

Each step takes the move whose sampled pass probability lands closest to the band center, with a
small bonus (:data:`DIVERSITY_BONUS`) for adding a unit of a new module or kind, and stops when no
move gets closer. ``beam_width > 1`` keeps the best few drafts per seed (a small beam). Drafts
always respect exclusivity keys and ``max_units``; the returned best draft per seed also satisfies
``min_units``, ``max_hidden_fraction`` and ``require_visible``. All seeds advance together, so each
step is a single batched model query (``IrtPosteriorSample.pass_probabilities``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from envloom.difficulty._arrays import FloatArray
from envloom.difficulty.base import PosteriorSample
from envloom.difficulty.irt import SpecLike
from envloom.families.base import VariantConstraints
from envloom.schemas._base import KnobValue
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantSpec
from envloom.teacher.holdout import unit_module
from envloom.teacher.knobs import KnobSpace

__all__ = [
    "ADD_TRIALS",
    "DIVERSITY_BONUS",
    "MAX_SEARCH_STEPS",
    "Draft",
    "Pool",
    "SearchResult",
    "sample_probabilities",
    "subset_search",
]

#: Units tried per "add" step and draft [DEFAULT].
ADD_TRIALS = 6
#: Search steps per seed [DEFAULT].
MAX_SEARCH_STEPS = 8
#: Ranking bonus for adding a unit of a module or kind not yet in the draft [DEFAULT].
DIVERSITY_BONUS = 0.02


@dataclass(frozen=True, slots=True)
class Draft:
    """A cheap, unhashed variant for batched model queries (implements ``SpecLike``)."""

    repo_id: str
    repo_asset_version: str
    family: str
    family_version: str
    unit_ids: tuple[str, ...]
    knobs: Mapping[str, KnobValue]
    variant_id: str = ""

    def to_spec(self) -> VariantSpec:
        """The hashed variant spec."""
        return VariantSpec.create(
            repo_id=self.repo_id,
            repo_asset_version=self.repo_asset_version,
            family=self.family,
            family_version=self.family_version,
            unit_ids=self.unit_ids,
            knobs=self.knobs,
        )


@dataclass(slots=True)
class Pool:
    """Units of one ``(repo, family)`` usable on one side of the holdout split, sorted by ID."""

    repo_id: str
    family: str
    family_version: str
    units: tuple[Unit, ...]
    constraints: VariantConstraints
    knob_space: KnobSpace
    ids: tuple[str, ...] = field(init=False)
    keys: tuple[frozenset[str], ...] = field(init=False)
    hidden: tuple[bool, ...] = field(init=False)
    modules: tuple[str, ...] = field(init=False)
    classes: tuple[str, ...] = field(init=False)
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        """Precompute per-unit lookups."""
        self.units = tuple(sorted(self.units, key=lambda u: u.unit_id))
        self.ids = tuple(u.unit_id for u in self.units)
        self.keys = tuple(frozenset(u.exclusivity_keys) for u in self.units)
        self.hidden = tuple(u.observability == "hidden" for u in self.units)
        self.modules = tuple(unit_module(u) or "" for u in self.units)
        self.classes = tuple(f"{u.kind}:{u.features.get('op', '')}" for u in self.units)
        self.index = {uid: i for i, uid in enumerate(self.ids)}

    @property
    def repo_asset_version(self) -> str:
        """Asset version of the pool's units."""
        return self.units[0].repo_asset_version

    def valid(self, members: Sequence[int]) -> bool:
        """Whether a unit set meets the family's constraints (exclusivity holds by construction)."""
        c = self.constraints
        n = len(members)
        if not c.min_units <= n <= c.max_units or n == 0:
            return False
        hidden = sum(self.hidden[i] for i in members)
        return hidden <= c.max_hidden_fraction * n + 1e-9 and n - hidden >= c.require_visible

    def draft(self, members: Sequence[int], knobs: Mapping[str, KnobValue]) -> Draft:
        """A draft of the unit set (members are sorted pool indices)."""
        return Draft(
            self.repo_id,
            self.repo_asset_version,
            self.family,
            self.family_version,
            tuple(self.ids[i] for i in members),
            knobs,
        )

    def spec(self, members: Sequence[int], knobs: Mapping[str, KnobValue]) -> VariantSpec:
        """The variant spec of a unit set."""
        return VariantSpec.create(
            repo_id=self.repo_id,
            repo_asset_version=self.repo_asset_version,
            family=self.family,
            family_version=self.family_version,
            unit_ids=[self.ids[i] for i in members],
            knobs=knobs,
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Best valid draft found from one seed."""

    pool: Pool
    members: tuple[int, ...]
    knobs: Mapping[str, KnobValue]
    p: float


@dataclass(slots=True)
class _State:
    seed: int
    members: tuple[int, ...]
    knobs: dict[str, KnobValue]
    bonus: float = 0.0
    p: float = 0.0


def sample_probabilities(
    sample: PosteriorSample, drafts: Sequence[Draft | VariantSpec], policy_version: str
) -> FloatArray:
    """Sampled pass probabilities of many drafts or specs.

    Uses the sample's batched ``pass_probabilities`` (``IrtPosteriorSample``) when it has one;
    any other :class:`~envloom.difficulty.PosteriorSample` is queried spec by spec.
    """
    batched = getattr(sample, "pass_probabilities", None)
    if callable(batched):
        queries: Sequence[SpecLike] = drafts
        return np.asarray(batched(queries, policy_version), dtype=np.float64)
    return np.asarray(
        [
            sample.pass_probability(
                d if isinstance(d, VariantSpec) else d.to_spec(), policy_version
            )
            for d in drafts
        ],
        dtype=np.float64,
    )


def _start(pool: Pool, seed_unit: int, rng: np.random.Generator) -> tuple[int, ...]:
    members = [seed_unit]
    keys = set(pool.keys[seed_unit])
    need = pool.constraints.min_units
    tries = 0
    while len(members) < need and tries < 20 * need:
        tries += 1
        j = int(rng.integers(0, len(pool.ids)))
        if j in members or keys & pool.keys[j]:
            continue
        members.append(j)
        keys |= pool.keys[j]
    return tuple(sorted(members))


def _moves(
    pool: Pool,
    st: _State,
    p: float,
    band: tuple[float, float],
    rng: np.random.Generator,
    seed_index: int,
) -> list[_State]:
    _, hi = band
    out: list[_State] = []
    harder = p > hi
    if harder and len(st.members) < pool.constraints.max_units:
        keys: set[str] = set()
        for i in st.members:
            keys |= pool.keys[i]
        mods = {pool.modules[i] for i in st.members}
        classes = {pool.classes[i] for i in st.members}
        tried: set[int] = set()
        draws = rng.integers(0, len(pool.ids), size=3 * ADD_TRIALS).tolist()
        for j in draws:
            if len(tried) >= ADD_TRIALS:
                break
            if j in tried or j in st.members or keys & pool.keys[j]:
                continue
            tried.add(j)
            bonus = DIVERSITY_BONUS * (
                (pool.modules[j] not in mods) + (pool.classes[j] not in classes)
            )
            members = tuple(sorted((*st.members, j)))
            out.append(_State(seed_index, members, st.knobs, bonus))
    if not harder and len(st.members) > max(pool.constraints.min_units, 1):
        for i in st.members:
            members = tuple(m for m in st.members if m != i)
            out.append(_State(seed_index, members, st.knobs))
    for move in pool.knob_space.moves(st.knobs):
        if move.harder != harder:
            continue
        knobs = pool.knob_space.apply(st.knobs, move)
        if knobs is not None:
            out.append(_State(seed_index, st.members, knobs))
    return out


def subset_search(
    seeds: Sequence[tuple[Pool, int]],
    sample: PosteriorSample,
    policy_version: str,
    band: tuple[float, float],
    rng: np.random.Generator,
    *,
    beam_width: int = 1,
    max_steps: int = MAX_SEARCH_STEPS,
) -> list[SearchResult | None]:
    """Run the local search from every seed ``(pool, unit index)``; best valid draft per seed.

    Args:
        seeds: Pools and seed unit indices.
        sample: The proposal's posterior draw.
        policy_version: Version the draw is evaluated for.
        band: Target band; the search aims at its center.
        rng: Generator for trial units (consumed in seed order: deterministic).
        beam_width: Drafts kept per seed and step (1 = greedy).
        max_steps: Search steps per seed.

    Returns:
        Per seed, the valid draft closest to the band center (``None`` if none was valid).
    """
    lo, hi = band
    center = 0.5 * (lo + hi)
    beams: list[list[_State]] = []
    for s, (pool, unit) in enumerate(seeds):
        knobs = pool.knob_space.normalize({}) or {}
        beams.append([_State(s, _start(pool, unit, rng), knobs)])
    best: list[SearchResult | None] = [None] * len(seeds)
    best_d = [np.inf] * len(seeds)
    frontier = [st for beam in beams for st in beam]
    seen: list[set[tuple[tuple[int, ...], str]]] = [
        {(st.members, repr(st.knobs))} for st in frontier
    ]
    active_d = [np.inf] * len(seeds)
    for step in range(max_steps + 1):
        if not frontier:
            break
        drafts = [seeds[st.seed][0].draft(st.members, st.knobs) for st in frontier]
        probs = sample_probabilities(sample, drafts, policy_version)
        by_seed: dict[int, list[tuple[float, float, int, _State]]] = {}
        for k, (st, p) in enumerate(zip(frontier, probs.tolist(), strict=True)):
            st.p = p
            pool = seeds[st.seed][0]
            d = abs(p - center)
            if pool.valid(st.members) and d < best_d[st.seed]:
                best_d[st.seed] = d
                best[st.seed] = SearchResult(pool, st.members, dict(st.knobs), p)
            by_seed.setdefault(st.seed, []).append((d - st.bonus, d, k, st))
        if step == max_steps:
            break
        nxt: list[_State] = []
        for s in sorted(by_seed):
            ranked = sorted(by_seed[s], key=lambda x: (x[0], x[2]))
            improving = [x for x in ranked if x[1] < active_d[s]]
            if not improving or best_d[s] <= hi - center:
                continue  # no progress, or a valid draft is already inside the band
            active_d[s] = min(x[1] for x in improving)
            for _, _, _, st in improving[:beam_width]:
                if lo <= st.p <= hi:
                    continue
                for mv in _moves(seeds[s][0], st, st.p, band, rng, s):
                    key = (mv.members, repr(mv.knobs))
                    if key in seen[s]:
                        continue
                    seen[s].add(key)
                    nxt.append(mv)
        frontier = nxt
    return best
