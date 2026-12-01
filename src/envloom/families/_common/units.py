"""Helpers about units and test withholding shared by the two families."""

from collections import defaultdict

from envloom.families._common import cst as cstx
from envloom.families._common.repo import RepoIndices, Tree, node_file, node_function
from envloom.schemas.unit import Unit

__all__ = ["base_tree", "killing_tests", "withhold_tests"]


def killing_tests(unit: Unit) -> list[str]:
    """All killing tests of a unit (visible and hidden), sorted."""
    kt = unit.evidence.get("killing_tests")
    if not isinstance(kt, dict):
        return []
    out: set[str] = set()
    for key in ("visible", "hidden"):
        vals = kt.get(key)
        if isinstance(vals, list):
            out.update(str(v) for v in vals)
    return sorted(out)


def withhold_tests(tree: Tree, tests: set[str]) -> Tree:
    """Remove the test functions behind node IDs ``tests`` from a tree (any parametrization)."""
    by_file: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for nid in tests:
        by_file[node_file(nid)].add(node_function(nid))
    out = dict(tree)
    for file, funcs in sorted(by_file.items()):
        if file not in tree:
            continue
        data, executable = tree[file]
        out[file] = (cstx.drop_tests(data.decode("utf-8"), funcs, file).encode(), executable)
    return out


def base_tree(pristine: Tree, idx: RepoIndices) -> Tree:
    """What the repository base image holds at ``/app``: the fork without hidden tests.

    Used to emulate a container locally; tasks never depend on it byte for byte, because
    overlays ship whole files for everything a family changes.
    """
    return withhold_tests(pristine, set(idx.tests_hidden))
