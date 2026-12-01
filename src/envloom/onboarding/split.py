"""Step 9 of onboarding: the seeded visible/hidden test split (``docs/03`` §2).

One split per repository version, shared by every task, so hidden tests never leak through other
tasks. The split is made over **test groups** (:mod:`envloom.onboarding.visible`): all node IDs of
one test definition are visible together or hidden together, so hidden tests can be removed from
the repo base image. Stratified by test module: each module contributes ``ratio`` of its groups to
the visible set, with seeded stochastic rounding so small modules are not all rounded the same way.
Groups that cannot be pruned from the source are always visible.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from envloom.seeding import make_rng

__all__ = ["split_tests"]


def split_tests(
    tests: Sequence[str],
    *,
    seed: int,
    repo_id: str,
    ratio: float,
    stratify_by: Literal["module", "none"] = "module",
    groups: Mapping[str, str] | None = None,
    forced_visible: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    """Split node IDs into sorted ``(visible, hidden)`` lists.

    Args:
        tests: Usable node IDs.
        seed: Global seed; randomness comes from ``rng(seed, "onboard", repo_id, "split")``
            (``docs/09`` §2) and modules are processed in sorted order.
        repo_id: Repository ID (part of the seed scope).
        ratio: Visible fraction of groups per module.
        stratify_by: ``module`` or ``none``.
        groups: Node ID -> group key (defaults to one group per node ID).
        forced_visible: Group keys that are always visible.
    """
    rng = make_rng(seed, "onboard", repo_id, "split")
    group_of = {t: (groups or {}).get(t, t) for t in set(tests)}
    members: dict[str, list[str]] = defaultdict(list)
    for test, group in sorted(group_of.items()):
        members[group].append(test)
    strata: dict[str, list[str]] = defaultdict(list)
    forced = set(forced_visible)
    for group in sorted(members):
        if group not in forced:
            strata[group.split("::", 1)[0] if stratify_by == "module" else ""].append(group)
    visible_groups = set(forced & set(members))
    for key in sorted(strata):
        keys = strata[key]
        order = rng.permutation(len(keys))
        exact = ratio * len(keys)
        n_visible = int(exact) + int(rng.random() < exact - int(exact))
        visible_groups.update(keys[int(i)] for i in order[:n_visible])
    visible = sorted(t for g in visible_groups for t in members[g])
    hidden = sorted(t for g, ts in members.items() if g not in visible_groups for t in ts)
    return visible, hidden
