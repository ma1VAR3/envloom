"""Difficulty-model wiring of a workspace: UnitInfo from catalog + registry, prior, events."""

import logging
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from pydantic import BaseModel

from envloom.difficulty import GLOBAL_PRIOR_KEY, FamilyMeta, IrtModel
from envloom.families.base import KnobDirection, RewardDistribution
from envloom.families.bugfix import Bugfix
from envloom.families.reconstruct import ReconstructFamily
from envloom.families.testwrite import TestwriteFamily
from envloom.schemas._base import RewardMode
from envloom.schemas.events import Event, ModelUpdatedEvent
from envloom.sim import (
    SYNTHETIC_FAMILY,
    SimulatedStudent,
    SimWorld,
    StudentConfig,
    WorldConfig,
    create_synthetic_workspace,
    stub_task_id,
)
from envloom.sim.family import SyntheticFamily
from envloom.workspace import Workspace
from envloom.workspace.difficulty import WorkspaceUnitInfo, family_meta, knob_levels

WORLD = WorldConfig(seed=5, n_repos=3, units_per_repo=10)


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[Workspace]:
    """A small synthetic workspace."""
    with create_synthetic_workspace(
        tmp_path / "ws",
        WORLD,
        config={"resources": {"local_cache_dir": str(tmp_path / "cache")}},
    ) as workspace:
        yield workspace


def test_knob_levels_follow_literal_order() -> None:
    assert knob_levels(TestwriteFamily().knob_schema()) == {
        "existing_tests": ["none", "partial", "full_minus_scope"],
        "scope": ["function", "class", "module"],
        "visibility": ["white_box", "black_box"],
    }
    assert knob_levels(ReconstructFamily().knob_schema()) == {
        "keep_tests_visible": ["all", "partial", "none"],
        "stub_style": ["raise", "pass", "delete"],
    }
    assert knob_levels(Bugfix().knob_schema()) == {}


@pytest.mark.parametrize(
    ("family", "mode", "expected"),
    [
        (Bugfix(), None, "all"),
        (Bugfix(), "fraction", "fraction"),
        (TestwriteFamily(), None, "fraction"),
        (TestwriteFamily(), "binary", "fraction"),  # threshold_fraction -> fraction
        (ReconstructFamily(), None, "all"),
        (SyntheticFamily(), None, "all"),
    ],
)
def test_family_meta_maps_composition_rules(
    family: Bugfix | TestwriteFamily | ReconstructFamily | SyntheticFamily,
    mode: RewardMode | None,
    expected: str,
) -> None:
    meta = family_meta(family, mode)
    assert meta.composition == expected
    assert dict(meta.knob_directions) == dict(family.knob_directions())


def test_ordinal_knob_directions_are_consistent() -> None:
    # Every literal knob's direction refers to the Literal order; "unknown" would drop the sign.
    for family in (TestwriteFamily(), ReconstructFamily()):
        meta = family_meta(family)
        for knob in meta.knob_levels:
            assert meta.knob_directions[knob] in ("harder_up", "harder_down")
    rec = family_meta(ReconstructFamily())
    # Fewer visible tests (later levels) make reconstruction harder (docs/19 §2).
    assert rec.knob_directions["keep_tests_visible"] == "harder_up"


class _CustomRule:
    name = "weighted_median"

    def predict(self, unit_success: object, knobs: Mapping[str, object]) -> RewardDistribution:
        return RewardDistribution.bernoulli(0.5)


class _CustomFamily(SyntheticFamily):
    name = "customfam"

    def composition(self, reward_mode: RewardMode) -> _CustomRule:
        return _CustomRule()

    def knob_schema(self) -> type[BaseModel]:
        return BaseModel

    def knob_directions(self) -> Mapping[str, KnobDirection]:
        return {}


def test_unsupported_rule_becomes_opaque(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        meta = family_meta(_CustomFamily())
    assert meta == FamilyMeta(composition="opaque")
    assert "weighted_median" in caplog.text
    assert family_meta(_CustomFamily(), composition="all").composition == "all"


def test_unit_info_reads_catalog_and_registry(ws: Workspace) -> None:
    world = SimWorld.generate(WORLD)
    info = WorkspaceUnitInfo(ws)
    unit = world.units[0]
    assert info.unit_features(unit.unit_id) == dict(unit.features)
    assert info.unit_features("u-0000000000000000") is None
    meta = info.family_meta(SYNTHETIC_FAMILY)
    assert meta is not None and meta.composition == "all"
    assert meta.knob_directions["decoys"] == "harder_up"
    assert info.family_meta("nosuchfamily") is None
    assert info.preload(family=SYNTHETIC_FAMILY) == len(world.units)
    fraction = WorkspaceUnitInfo(ws, reward_modes={SYNTHETIC_FAMILY: "fraction"})
    meta_f = fraction.family_meta(SYNTHETIC_FAMILY)
    assert meta_f is not None and meta_f.composition == "fraction"


def test_difficulty_model_learns_publishes_and_saves_prior(ws: Workspace) -> None:
    world = SimWorld.generate(WORLD)
    events: list[Event] = []
    ws.subscribe(events.append)
    model = ws.difficulty_model(seed=3)
    assert isinstance(model, IrtModel)
    student = SimulatedStudent(world, StudentConfig(seed=4))
    model.advance(student.policy_version, 0)
    specs = [
        s
        for repo in world.repo_ids
        for s in ws.sample_specs(SYNTHETIC_FAMILY, repo, n=6, units_per_task=2, seed=1)
    ]
    results = student.run(specs, group_size=4)
    model.observe(results, {stub_task_id(s): s for s in specs})
    report = model.refit()
    assert report.kind == "refit" and report.n_observations == 2 * len(results)
    ws.events.flush()
    updates = [e for e in events if isinstance(e, ModelUpdatedEvent)]
    assert [e.payload.kind for e in updates] == ["online", "refit"]
    assert updates[0].payload.metrics["n_observations"] == 2 * len(results)
    assert "nll_after_per_obs" in updates[1].payload.metrics

    assert ws.load_difficulty_prior() is None
    prior = ws.save_difficulty_prior(model)
    assert ws.storage.exists(GLOBAL_PRIOR_KEY)
    assert ws.load_difficulty_prior() == prior
    assert prior.n_repos == 3 and prior.families[SYNTHETIC_FAMILY].n_units > 0
    # A new model starts from the saved prior: an unseen unit gets the fitted feature weights.
    fresh = ws.difficulty_model(seed=3, publish_events=False)
    cold = ws.difficulty_model(seed=3, use_global_prior=False, publish_events=False)
    unseen = next(s for s in ws.sample_specs(SYNTHETIC_FAMILY, world.repo_ids[0], n=40, seed=9))
    assert fresh.predict(unseen).p_mean != cold.predict(unseen).p_mean
    ws.events.flush()
    assert len([e for e in events if isinstance(e, ModelUpdatedEvent)]) == 2


def test_default_seed_is_derived_from_the_workspace(ws: Workspace) -> None:
    assert ws.difficulty_model().seed == ws.difficulty_model().seed
    assert ws.difficulty_model(seed=7).seed == 7
