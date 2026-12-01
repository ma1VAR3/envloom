"""Step 9 of onboarding: the seeded visible/hidden test split (``docs/03`` §2).

One split per repository version, shared by every task, so hidden tests never leak through other
tasks. Stratified by test module: each module contributes ``ratio`` of its tests to the visible
set, with seeded stochastic rounding so small modules are not all rounded the same way.
"""

from collections import defaultdict
from collections.abc import Sequence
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
) -> tuple[list[str], list[str]]:
    """Split node IDs into sorted ``(visible, hidden)`` lists.

    Randomness comes from ``rng(seed, "onboard", repo_id, "split")`` (``docs/09`` §2); modules are
    processed in sorted order, so the result is a pure function of the inputs.
    """
    rng = make_rng(seed, "onboard", repo_id, "split")
    groups: dict[str, list[str]] = defaultdict(list)
    for test in sorted(set(tests)):
        key = test.split("::", 1)[0] if stratify_by == "module" else ""
        groups[key].append(test)
    visible: list[str] = []
    hidden: list[str] = []
    for key in sorted(groups):
        members = groups[key]
        order = rng.permutation(len(members))
        exact = ratio * len(members)
        n_visible = int(exact) + int(rng.random() < exact - int(exact))
        chosen = {members[int(i)] for i in order[:n_visible]}
        for test in members:
            (visible if test in chosen else hidden).append(test)
    return sorted(visible), sorted(hidden)
