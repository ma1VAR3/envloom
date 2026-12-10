"""E1 on envloom.sim: recovery, calibration vs baselines, tracking, and the stub teacher."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from envloom.config.models import DifficultyConfig, DifficultyPriors
from envloom.ids import canonical_json
from envloom.sim import (
    SimulatedStudent,
    SimWorld,
    StudentConfig,
    TrainingCurve,
    WorldConfig,
    create_synthetic_workspace,
    load_world,
)
from envloom.sim.curriculum import CurriculumConfig, band_select, run_curriculum
from envloom.sim.experiments import (
    LearningScenario,
    StaticResult,
    StaticScenario,
    random_specs,
    run_learning,
    run_static,
)

ROOT = Path(__file__).resolve().parents[2]
SMALL_WORLD = WorldConfig(n_repos=4, units_per_repo=24)
CFG = DifficultyConfig(priors=DifficultyPriors(tau_per_1k_steps=1.0))


def _static(seed: int = 1) -> StaticScenario:
    return StaticScenario(
        seed=seed,
        world=SMALL_WORLD,
        thetas=[-0.8, 0.0, 0.8],
        train_specs_per_version=80,
        test_specs_per_version=30,
        holdout_test_specs=60,
        difficulty=CFG,
    )


@pytest.fixture(scope="module")
def static_result() -> StaticResult:
    return run_static(_static())


def test_random_specs_respect_exclusivity_and_exclusions() -> None:
    world = SimWorld.generate(SMALL_WORLD)
    rng = np.random.default_rng(0)
    specs = random_specs(world, world.repo_ids, 40, rng)
    assert len({s.variant_id for s in specs}) == 40
    for spec in specs:
        keys = [k for u in spec.unit_ids for k in world.unit(u).exclusivity_keys]
        assert len(keys) == len(set(keys))
    again = random_specs(
        world, world.repo_ids, 20, rng, exclude=frozenset(s.variant_id for s in specs)
    )
    assert not {s.variant_id for s in again} & {s.variant_id for s in specs}


def test_static_recovers_difficulties_and_beats_baselines(static_result: StaticResult) -> None:
    r = static_result
    assert r.recovery.b_corr > 0.85
    assert r.recovery.theta_diff_rmse < 0.3
    irt = r.unbuilt["irt"]
    for name in ("empirical", "beta", "logistic_n"):
        assert irt.log_loss < r.unbuilt[name].log_loss, name
        assert irt.brier < r.unbuilt[name].brier, name
    assert irt.ece < 0.08
    assert r.unbuilt_truth.model_log_loss - r.unbuilt_truth.oracle_log_loss < 0.05
    # A held-out repository after 16 observations from it (E2's criterion, on ground truth).
    assert r.holdout_warm_truth.mae < 0.15
    assert r.holdout_warm_truth.mae < r.holdout_cold_truth.mae + 0.02
    assert r.holdout_warm["irt"].log_loss < r.holdout_warm["logistic_n"].log_loss


def test_static_is_deterministic(static_result: StaticResult) -> None:
    again = run_static(_static())
    exclude = {"seconds"}
    assert canonical_json(again.model_dump(mode="json", exclude=exclude)) == canonical_json(
        static_result.model_dump(mode="json", exclude=exclude)
    )


def test_learning_student_is_tracked() -> None:
    result = run_learning(
        LearningScenario(
            seed=2,
            world=SMALL_WORLD,
            versions=10,
            groups_per_version=16,
            difficulty=CFG,
        )
    )
    assert result.drift_per_1k_steps > 0
    pre = result.prequential
    assert pre["irt"].log_loss < min(pre[n].log_loss for n in ("empirical", "beta", "logistic_n"))
    assert result.final_gain_rmse < 0.4
    assert len(result.theta_filtered) == 10


def test_tight_random_walk_cannot_follow_a_learning_student() -> None:
    # The pre-E1 default (0.05 per 1k steps) pins theta to its first version (E1 spike).
    scenario = LearningScenario(seed=2, world=SMALL_WORLD, versions=10, groups_per_version=16)
    tight = scenario.model_copy(
        update={"difficulty": DifficultyConfig(priors=DifficultyPriors(tau_per_1k_steps=0.05))}
    )
    loose = scenario.model_copy(update={"difficulty": CFG})
    assert run_learning(tight).final_gain_rmse > 2 * run_learning(loose).final_gain_rmse


def test_band_select_prefers_the_band_then_the_nearest() -> None:
    world = SimWorld.generate(SMALL_WORLD)
    specs = random_specs(world, world.repo_ids, 5, np.random.default_rng(1))
    chosen = band_select(specs, [0.9, 0.5, 0.1, 0.3, 0.8], 3, (0.25, 0.75))
    assert chosen == [specs[1], specs[3], specs[4]]
    assert band_select(specs, [0.9, 0.5, 0.1, 0.3, 0.8], 1, (0.25, 0.75)) == [specs[1]]


def test_stub_teacher_has_fewer_zero_variance_groups(tmp_path: Path) -> None:
    curve = TrainingCurve(theta0=-1.0, gain=2.0, scale=150.0)
    shares = {}
    for strategy in ("uniform", "band"):
        location = tmp_path / strategy
        with create_synthetic_workspace(
            location,
            SMALL_WORLD.model_copy(update={"seed": 4}),
            config={"resources": {"local_cache_dir": str(tmp_path / "cache")}},
        ) as ws:
            student = SimulatedStudent(load_world(ws), StudentConfig(seed=4, curve=curve))
            stats = run_curriculum(
                ws,
                student,
                strategy,
                CurriculumConfig(steps=8, groups_per_step=8, pool_per_repo_and_size=10, seed=4),
            )
        assert stats.rollouts == 8 * 8 * 8
        shares[strategy] = stats
    assert shares["band"].zero_variance_share < shares["uniform"].zero_variance_share
    assert shares["band"].true_in_band_share > shares["uniform"].true_in_band_share


@pytest.mark.slow
def test_e1_script_smoke(tmp_path: Path) -> None:
    out = tmp_path / "e1"
    cmd = [sys.executable, str(ROOT / "scripts" / "e1_simulated_students.py"), "--out", str(out)]
    cmd += ["--seeds", "1", "--section", "static", "--section", "teacher"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr
    assert "## static" in done.stdout and "## teacher" in done.stdout
    assert (out / "static.json").exists() and (out / "teacher.md").exists()
