"""BanditTeacher (docs/07)."""

import json
import math
from collections import Counter

import pytest

from envloom.config.models import TeacherConfig
from envloom.seeding import make_rng
from envloom.sim import SimulatedStudent, SimWorld, StudentConfig, SyntheticFamily, TrainingCurve
from envloom.sim.teaching import SimTeacherContext, sim_difficulty_model
from envloom.teacher import BanditTeacher, Teacher, TeacherContext
from tests.teacher.conftest import make_model, make_teacher, request, run_steps


class _AltFamily(SyntheticFamily):
    name = "alt"


def _cfg(**data: object) -> TeacherConfig:
    return TeacherConfig.model_validate(data)


def test_implements_protocols(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world)
    assert isinstance(teacher, Teacher)
    assert isinstance(ctx, TeacherContext)


def test_proposals_are_deterministic(world: SimWorld) -> None:
    runs = []
    for _ in range(2):
        teacher, ctx = make_teacher(world)
        props = run_steps(teacher, ctx, world, make_model(world), 3)
        runs.append([p.model_dump_json() for p in props] + [json.dumps(teacher.state_dict())])
    assert runs[0] == runs[1]


def test_state_round_trip_reproduces_proposals(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world)
    model = make_model(world)
    student = SimulatedStudent(world, StudentConfig(seed=3, curve=TrainingCurve()))
    run_steps(teacher, ctx, world, model, 3, student=student)
    state = json.loads(json.dumps(teacher.state_dict()))
    clone = BanditTeacher(ctx, seed=99)
    clone.load_state_dict(state)
    assert clone.state_dict() == teacher.state_dict()
    version = student.policy_version
    for k in range(2):
        a = teacher.propose(request(10 + k, version=version), model, make_rng(5, str(k)))
        b = clone.propose(request(10 + k, version=version), model, make_rng(5, str(k)))
        assert a.model_dump_json() == b.model_dump_json()
    assert clone.state_dict() == teacher.state_dict()
    with pytest.raises(ValueError):
        clone.load_state_dict({"format": "other"})


def test_holdout_repo_is_never_proposed_but_probed(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world, _cfg(holdout={"every_steps": 10, "probes": 4}))
    holdout = set(ctx.holdout_repos())
    props = run_steps(teacher, ctx, world, make_model(world), 4)
    assert teacher.holdout_plan().mode == "repo"
    for p in props:
        assert not holdout & {c.spec.repo_id for c in p.selected}
        assert {c.spec.repo_id for c in p.eval_probes} <= holdout
    assert all(len(p.eval_probes) == 4 for p in props)
    assert teacher.diagnostics()["holdout_gap"] is not None


def test_module_holdout_with_few_repos(world: SimWorld) -> None:
    ctx = SimTeacherContext(world, repos=list(world.repo_ids[:2]))
    teacher = BanditTeacher(ctx, _cfg(holdout={"probes": 6}), seed=1)
    props = run_steps(teacher, ctx, world, make_model(world), 3)
    plan = teacher.holdout_plan()
    assert plan.mode == "module" and plan.held_out_units
    probes = [c for p in props for c in p.eval_probes]
    assert probes
    for p in props:
        for c in p.selected:
            assert not plan.held_out_units.intersection(c.spec.unit_ids)
    for c in probes:
        assert set(c.spec.unit_ids) <= plan.held_out_units


def test_repo_share_cap(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world, holdout=0)
    history: list[str] = []
    for p in run_steps(teacher, ctx, world, make_model(world), 4):
        history += [c.spec.repo_id for c in p.selected]
        cap = max(math.floor(0.25 * len(history)), 1)
        assert max(Counter(history).values()) <= cap
    assert len(set(history)) == 6


def test_task_reuse_cap() -> None:
    from envloom.sim import WorldConfig

    tiny = SimWorld.generate(WorldConfig(seed=2, n_repos=1, units_per_repo=3))
    ctx = SimTeacherContext(tiny)
    teacher = BanditTeacher(ctx, _cfg(caps={"max_task_reuse": 2}, candidates_per_slot=4), seed=1)
    run_steps(teacher, ctx, tiny, make_model(tiny), 12, n=2)
    exposures = teacher.state_dict()["exposures"]
    assert isinstance(exposures, dict) and exposures
    assert max(v for v in exposures.values() if isinstance(v, int)) <= 2


def test_explore_floor(world: SimWorld) -> None:
    novelty = {"reuse": 5.0, "new_variant": 0.05, "new_repo": 0.05, "unit_novelty": False}
    shares = {}
    for floor in (0.0, 0.5):
        teacher, ctx = make_teacher(world, _cfg(novelty=novelty, caps={"explore_floor": floor}))
        props = run_steps(teacher, ctx, world, make_model(world), 5)
        late = [c for p in props[2:] for c in p.selected]
        shares[floor] = sum(c.kind != "reuse" for c in late) / len(late)
        for p in props:
            assert sum(c.kind != "reuse" for c in p.selected) >= math.ceil(floor * 16) or floor == 0
    assert shares[0.5] >= 0.5 > shares[0.0]


def test_family_mix_within_tolerance(world: SimWorld) -> None:
    families = {"synthetic": SyntheticFamily(), "alt": _AltFamily()}
    ctx = SimTeacherContext(world, families=families, family_mix={"synthetic": 0.75, "alt": 0.25})
    model = sim_difficulty_model(world, families=["alt", "synthetic"])
    model.advance("sim-v0", 0, new_chain=True)
    teacher = BanditTeacher(ctx, seed=1)
    fams = [c.spec.family for p in run_steps(teacher, ctx, world, model, 4) for c in p.selected]
    share = fams.count("alt") / len(fams)
    assert 0.15 <= share <= 0.35 + 1e-9


def test_selected_tasks_sit_in_the_band(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world)
    props = run_steps(teacher, ctx, world, make_model(world), 6)
    last = props[-1]
    records = {r.variant_id: r for r in last.scored}
    selected = [records[c.spec.variant_id] for c in last.selected]
    assert sum(0.25 <= r.p_mean <= 0.75 for r in selected) / len(selected) >= 0.7
    assert {c.spec.variant_id for c in last.selected} <= set(records)
    assert len(last.scored) <= 3 * 16 + 16
    scores = [r.score for r in last.scored]
    assert scores == sorted(scores, reverse=True)


def test_knob_moves_ease_a_weak_policy(world: SimWorld) -> None:
    teacher, _ = make_teacher(world)
    model = make_model(world)
    model.advance("weak", 0, new_chain=True, prior_mean=-3.0, prior_sd=0.05)
    prop = teacher.propose(request(0, version="weak"), model, make_rng(1, "weak"))
    assert any(c.spec.knobs["hint_level"] != 0 for c in prop.selected)
    assert all(set(c.spec.knobs) == {"decoys", "hint_level", "stated_count"} for c in prop.selected)


def test_cold_start_widens_band_then_narrows(world: SimWorld) -> None:
    teacher, _ = make_teacher(world)
    model = make_model(world)
    band0, floor0 = teacher._band(model, "sim-v0")
    assert band0[0] < 0.2 and band0[1] > 0.8 and floor0 >= 0.4
    first = teacher.propose(request(0), model, make_rng(0, "cold"))
    assert len({c.spec.repo_id for c in first.selected}) == 5  # spread over all training repos
    student = SimulatedStudent(world, StudentConfig(seed=3, curve=TrainingCurve()))
    teacher2, ctx2 = make_teacher(world)
    model2 = make_model(world)
    run_steps(teacher2, ctx2, world, model2, 4, student=student)
    band1, floor1 = teacher2._band(model2, student.policy_version)
    assert band1[1] - band1[0] < band0[1] - band0[0] and floor1 < floor0


def test_exploration_widens_when_the_holdout_gap_grows(world: SimWorld) -> None:
    cfg = _cfg(holdout={"every_steps": 10, "probes": 16, "gap_tolerance_per_1k": 0.15})
    teacher, ctx = make_teacher(world, cfg)
    # No transfer: training repos improve, the held-out repo does not.
    curve = TrainingCurve(theta0=-0.5, gain=3.0, scale=60.0, transfer=0.0)
    student = SimulatedStudent(world, StudentConfig(seed=4, curve=curve))
    run_steps(teacher, ctx, world, make_model(world), 8, student=student)
    adjustments = teacher.drain_adjustments()
    assert teacher.exploration_multiplier > 1.0
    assert (
        adjustments
        and adjustments[0].new_weights["new_repo"] > adjustments[0].old_weights["new_repo"]
    )
    assert teacher.drain_adjustments() == []
    gap = teacher.diagnostics()["holdout_gap"]
    assert isinstance(gap, float) and gap > 0


def test_prefetch_targets_do_not_change_state(world: SimWorld) -> None:
    teacher, ctx = make_teacher(world)
    model = make_model(world)
    run_steps(teacher, ctx, world, model, 2)
    before = json.dumps(teacher.state_dict())
    specs = teacher.prefetch_targets(12, model, make_rng(0, "prefetch"))
    assert json.dumps(teacher.state_dict()) == before
    assert 0 < len(specs) <= 12
    archived = {c.spec.variant_id for c in ctx.archive()}
    assert not archived & {s.variant_id for s in specs}
    assert not set(ctx.holdout_repos()) & {s.repo_id for s in specs}
    for spec in specs:
        ctx.prefetch(spec)
    # Ready buffers are full now (per_repo = 4 x 5 repos = 20 > 12): the rest is requested.
    more = teacher.prefetch_targets(40, model, make_rng(1, "prefetch"))
    assert len(more) == 20 - 12
    prop = teacher.propose(request(9, version=model.current_version or ""), model, make_rng(9, "p"))
    assert any(c.task_id is not None and c.kind != "reuse" for c in prop.selected)
    off = BanditTeacher(ctx, _cfg(prefetch={"per_repo": 0}))
    assert off.prefetch_targets(5, model, make_rng(0, "x")) == []


def test_update_settings_moves_the_target(world: SimWorld) -> None:
    means = {}
    for band in ((0.1, 0.35), (0.65, 0.9)):
        teacher, ctx = make_teacher(world)
        model = make_model(world)
        run_steps(teacher, ctx, world, model, 3)
        teacher.update_settings(_cfg(band=band))
        assert teacher.config.band == band
        version = model.current_version or ""
        prop = teacher.propose(request(7, version=version), model, make_rng(7, "u"))
        records = {r.variant_id: r for r in prop.scored}
        means[band] = sum(records[c.spec.variant_id].p_mean for c in prop.selected) / 16
    assert means[(0.65, 0.9)] > means[(0.1, 0.35)] + 0.2


def test_fraction_reward_mode_and_objectives(world: SimWorld) -> None:
    for kwargs, cfg in (
        ({"reward_modes": {"synthetic": "fraction"}}, None),
        ({}, _cfg(objective="variance")),
        ({}, _cfg(objective="frontier_eval")),
        ({"beam_width": 4}, _cfg(objective="sft_harvest")),
    ):
        teacher, ctx = make_teacher(world, cfg, **kwargs)
        props = run_steps(teacher, ctx, world, make_model(world), 2)
        assert all(len(p.selected) == 16 for p in props)
    with pytest.raises(ValueError):
        BanditTeacher(ctx, beam_width=0)


def test_empty_context_gives_an_empty_proposal(world: SimWorld) -> None:
    ctx = SimTeacherContext(world, repos=[])
    teacher = BanditTeacher(ctx)
    prop = teacher.propose(request(0), make_model(world), make_rng(0, "empty"))
    assert prop.selected == [] and prop.scored == [] and prop.eval_probes == []
    assert teacher.prefetch_targets(4, make_model(world), make_rng(0, "e")) == []


def test_substitution_moves_the_exposure(world: SimWorld) -> None:
    teacher, _ = make_teacher(world, holdout=0)
    model = make_model(world)
    prop = teacher.propose(request(0, n=4), model, make_rng(0, "sub"))
    before = teacher.state_dict()
    chosen = prop.selected[0].spec
    other = teacher.prefetch_targets(1, model, make_rng(1, "sub"))[0]
    teacher.substituted(chosen, other)
    after = teacher.state_dict()
    exp_before, exp_after = before["exposures"], after["exposures"]
    assert isinstance(exp_before, dict) and isinstance(exp_after, dict)
    was = exp_before.get(chosen.variant_id, 0)
    assert isinstance(was, int)
    assert exp_after.get(chosen.variant_id, 0) == was - 1
    assert exp_after.get(other.variant_id) == 1
    assert sum(v for v in exp_after.values() if isinstance(v, int)) == 4
    window = after["window"]
    assert isinstance(window, list) and len(window) == 4
