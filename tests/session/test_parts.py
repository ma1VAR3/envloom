"""Smaller session parts: family mix, trajectory keys, task specs, prefetcher."""

import pytest

from envloom.config.models import TeacherConfig
from envloom.errors import EnvloomError
from envloom.session.context import _fallback_family_mix, resolve_family_mix
from envloom.schemas.trajectory import trajectory_key
from envloom.session.trajectories import check_trajectory_ref
from envloom.sim import SYNTHETIC_FAMILY
from tests.session.conftest import WsFactory, open_stub


def test_family_mix_fallback_follows_docs_17() -> None:
    fams = ["bugfix", "reconstruct", "testwrite"]
    mix = _fallback_family_mix("bug_fixing", TeacherConfig(), fams)
    assert mix == pytest.approx({"bugfix": 0.7, "reconstruct": 0.15, "testwrite": 0.15})
    # Ineligible families are dropped and the rest renormalized.
    mix = _fallback_family_mix("bug_fixing", TeacherConfig(), ["testwrite", "reconstruct"])
    assert mix == pytest.approx({"reconstruct": 0.5, "testwrite": 0.5})
    assert _fallback_family_mix("general", TeacherConfig(), fams) == pytest.approx(
        dict.fromkeys(fams, 1 / 3)
    )
    explicit = TeacherConfig(families_mix={"bugfix": 0.6, "testwrite": 0.2, "detect": 0.2})
    assert _fallback_family_mix("test_writing", explicit, fams) == pytest.approx(
        {"bugfix": 0.75, "testwrite": 0.25}
    )
    assert _fallback_family_mix("general", TeacherConfig(), []) == {}
    # A goal whose families are all ineligible falls back to equal weights.
    assert resolve_family_mix("bug_fixing", TeacherConfig(), [SYNTHETIC_FAMILY]) == {
        SYNTHETIC_FAMILY: 1.0
    }


def test_trajectory_ref_convention() -> None:
    key = trajectory_key("s-ABC", "r-1")
    assert key == "trajectories/s-ABC/r-1.json"
    check_trajectory_ref(None, "s-ABC", "r-1")
    check_trajectory_ref(key, "s-ABC", "r-1")
    check_trajectory_ref("https://host/x.json", "s-ABC", "r-1")
    for bad in ("trajectories/s-OTHER/r-1.json", "r-1.json", "/abs/r-1.json"):
        with pytest.raises(EnvloomError, match="trajectory_ref"):
            check_trajectory_ref(bad, "s-ABC", "r-1")
    for bad_id in ("../x", ".hidden", "a@b", "a+b", "x" * 201, ""):
        with pytest.raises(ValueError):
            trajectory_key("s-ABC", bad_id)
        with pytest.raises(EnvloomError, match="trajectory_ref"):
            check_trajectory_ref(f"trajectories/s-ABC/{bad_id}.json", "s-ABC", bad_id)
    assert trajectory_key("s-ABC", "x" * 200).endswith(".json")


def test_context_view_of_a_synthetic_workspace(make_ws: WsFactory) -> None:
    ws = make_ws()
    with open_stub(ws) as sess:
        ctx = sess.engine.ctx
        repos = list(ctx.training_repos())
        assert repos == sorted(repos) and len(repos) == 3
        assert list(ctx.holdout_repos()) == []
        assert ctx.family_mix() == {SYNTHETIC_FAMILY: 1.0}
        assert list(ctx.families(repos[0])) == [SYNTHETIC_FAMILY]
        assert ctx.family(SYNTHETIC_FAMILY).name == SYNTHETIC_FAMILY
        units = ctx.units(repos[0], SYNTHETIC_FAMILY)
        assert len(units) == 12 and ctx.units(repos[0], SYNTHETIC_FAMILY) == units
        assert ctx.archive() == [] and ctx.ready() == []
        (h,) = sess.task_source().next_batch(1, timeout=10)
        assert ctx.spec_for_task(h.task_id) == sess.engine.spec_of(h.task_id)
        assert [c.task_id for c in ctx.archive()] == [h.task_id]
    # A new session in the same workspace starts with the archive built by the first one.
    with open_stub(ws, "second") as other:
        assert h.task_id in {c.task_id for c in other.engine.ctx.archive()}
