# ruff: noqa: T201  # a command-line script: its output is the report
"""Run the E1 simulated-student experiments and print Markdown tables (docs/13 §E1).

Usage::

    uv run python scripts/e1_simulated_students.py --out e1-results [--seeds 3] [--section ...]

Sections: ``static`` (recovery and calibration at the default settings), ``hyper`` (one-at-a-time
hyperparameter sensitivity), ``misspec`` (misspecified worlds), ``tau`` (random-walk scale vs drift
rate and version spacing), ``learning`` (TrainingCurve student, prequential), ``teacher`` (stub
teacher vs uniform at equal rollout budget). Every run is deterministic given its seed; results
are written to ``<out>/<section>.json`` and the tables to ``<out>/<section>.md``. Free: no network,
no paid calls. Results are recorded in docs/spikes/E1-simulated-students.md.
"""

import argparse
import json
import statistics
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from envloom.config.models import DifficultyConfig
from envloom.sim import (
    Misspecification,
    ScheduledCurve,
    SimulatedStudent,
    StudentConfig,
    TrainingCurve,
    WorldConfig,
    create_synthetic_workspace,
    load_world,
)
from envloom.sim.curriculum import CurriculumConfig, run_curriculum
from envloom.sim.experiments import (
    LearningResult,
    LearningScenario,
    StaticResult,
    StaticScenario,
    run_learning,
    run_static,
)

SECTIONS = ("static", "hyper", "misspec", "tau", "learning", "teacher")


def _cfg(**priors: float) -> DifficultyConfig:
    base = DifficultyConfig()
    nodes = priors.pop("quadrature_nodes", None)
    cfg = base.model_copy(update={"priors": base.priors.model_copy(update=priors)})
    if nodes is not None:
        cfg = cfg.model_copy(update={"quadrature_nodes": int(nodes)})
    return cfg


def _ms(values: Iterable[float], digits: int = 3) -> str:
    vals = list(values)
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{statistics.fmean(vals):.{digits}f} ± {statistics.stdev(vals):.{digits}f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _static_row(label: str, results: Sequence[StaticResult]) -> list[str]:
    return [
        label,
        _ms(r.recovery.b_corr for r in results),
        _ms(r.recovery.b_slope for r in results),
        _ms(r.recovery.theta_diff_rmse for r in results),
        _ms(r.unbuilt["irt"].log_loss for r in results),
        _ms(r.unbuilt_truth.model_log_loss - r.unbuilt_truth.oracle_log_loss for r in results),
        _ms(r.unbuilt["irt"].ece for r in results),
        _ms(r.unbuilt_truth.mae for r in results),
        _ms(r.holdout_warm["irt"].ece for r in results),
        _ms(r.holdout_warm_truth.mae for r in results),
    ]


STATIC_HEADER = [
    "setting",
    "corr b",
    "slope b",
    "RMSE Δθ",
    "LL unbuilt",
    "LL - oracle",
    "ECE unbuilt",
    "MAE vs truth",
    "ECE held-out (16 obs)",
    "MAE held-out",
]


def section_static(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """Recovery and calibration at the default settings."""
    results = [run_static(StaticScenario(seed=s)) for s in seeds]
    names = ("irt", "logistic_n", "empirical", "beta")
    rows = []
    for name in names:
        rows.append(
            [
                name,
                _ms(r.unbuilt[name].log_loss for r in results),
                _ms(r.unbuilt[name].brier for r in results),
                _ms(r.unbuilt[name].ece for r in results),
                _ms(r.holdout_cold[name].log_loss for r in results),
                _ms(r.holdout_cold[name].ece for r in results),
                _ms(r.holdout_warm[name].log_loss for r in results),
                _ms(r.holdout_warm[name].brier for r in results),
                _ms(r.holdout_warm[name].ece for r in results),
                _ms(r.zero_variance[name]["accuracy"] for r in results),
            ]
        )
    rows.append(
        [
            "oracle (true p)",
            _ms(r.unbuilt_truth.oracle_log_loss for r in results),
            "",
            "",
            _ms(r.holdout_cold_truth.oracle_log_loss for r in results),
            "",
            _ms(r.holdout_warm_truth.oracle_log_loss for r in results),
            "",
            "",
            "",
        ]
    )
    calib = _table(
        [
            "predictor",
            "LL unbuilt",
            "Brier unbuilt",
            "ECE unbuilt",
            "LL held-out (0 obs)",
            "ECE held-out (0 obs)",
            "LL held-out (16 obs)",
            "Brier held-out (16 obs)",
            "ECE held-out (16 obs)",
            "ZV-group acc.",
        ],
        rows,
    )
    rec = _table(
        ["metric", "value (mean ± sd over seeds)"],
        [
            ["units observed", _ms((r.recovery.n_units for r in results), 0)],
            ["corr(b̂, b)", _ms(r.recovery.b_corr for r in results)],
            ["slope b̂ on b", _ms(r.recovery.b_slope for r in results)],
            ["RMSE of θ_v - θ_0", _ms(r.recovery.theta_diff_rmse for r in results)],
            ["RMSE of θ_v (aligned)", _ms(r.recovery.theta_abs_rmse for r in results)],
            [
                "unit-level LL unbuilt",
                _ms(r.unbuilt_unit.log_loss for r in results if r.unbuilt_unit),
            ],
            ["MAE vs true p, unbuilt", _ms(r.unbuilt_truth.mae for r in results)],
            ["MAE vs true p, held-out 0 obs", _ms(r.holdout_cold_truth.mae for r in results)],
            ["MAE vs true p, held-out 16 obs", _ms(r.holdout_warm_truth.mae for r in results)],
            ["seconds per run", _ms(r.seconds for r in results)],
        ],
    )
    md = "### Recovery\n\n" + rec + "\n\n### Calibration vs baselines\n\n" + calib
    return [r.model_dump(mode="json") for r in results], md


def _sweep(
    seeds: Sequence[int], settings: Sequence[tuple[str, Callable[[int], StaticScenario]]]
) -> tuple[list[dict[str, Any]], str]:
    out: list[dict[str, Any]] = []
    rows = []
    for label, make in settings:
        results = [run_static(make(s)) for s in seeds]
        out += [{"label": label, **r.model_dump(mode="json")} for r in results]
        rows.append(_static_row(label, results))
        print(f"  {label}", file=sys.stderr)
    return out, _table(STATIC_HEADER, rows)


def section_hyper(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """One-at-a-time sensitivity to the model's hyperparameters (static scenario)."""
    grid: list[tuple[str, dict[str, float]]] = [("default", {})]
    grid += [(f"tau={v}", {"tau_per_1k_steps": v}) for v in (0.05, 0.25, 0.5, 2.0, 4.0)]
    grid += [(f"b_sd={v}", {"b_sd": v}) for v in (0.5, 2.0)]
    grid += [(f"rollout_sd={v}", {"rollout_sd": v}) for v in (0.0, 0.5, 1.5)]
    grid += [(f"task_sd={v}", {"task_sd": v}) for v in (0.0, 0.6)]
    grid += [(f"quadrature_nodes={v}", {"quadrature_nodes": v}) for v in (4, 8, 32)]
    settings = [
        (label, lambda s, p=p: StaticScenario(seed=s, difficulty=_cfg(**p))) for label, p in grid
    ]
    return _sweep(seeds, settings)


def section_misspec(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """Robustness to misspecified worlds and students (static scenario)."""

    def world(**m: Any) -> WorldConfig:
        return WorldConfig(n_repos=6, units_per_repo=40, misspec=Misspecification(**m))

    grid: list[tuple[str, Callable[[int], StaticScenario]]] = [
        ("well specified", lambda s: StaticScenario(seed=s)),
        ("2PL a_u, sd 0.3", lambda s: StaticScenario(seed=s, world=world(discrimination_sd=0.3))),
        ("2PL a_u, sd 0.6", lambda s: StaticScenario(seed=s, world=world(discrimination_sd=0.6))),
        ("interactions sd 0.5", lambda s: StaticScenario(seed=s, world=world(interaction_sd=0.5))),
        ("interactions sd 1.0", lambda s: StaticScenario(seed=s, world=world(interaction_sd=1.0))),
        (
            "nonlinear feature 0.3",
            lambda s: StaticScenario(seed=s, world=world(feature_nonlinearity=0.3)),
        ),
        ("load linear", lambda s: StaticScenario(seed=s, world=world(load_shape="linear"))),
        ("load sqrt", lambda s: StaticScenario(seed=s, world=world(load_shape="sqrt"))),
        (
            "3 skills, sd 0.7",
            lambda s: StaticScenario(seed=s, world=world(n_skills=3), skill_sd=0.7),
        ),
        ("per-repo ability sd 0.5", lambda s: StaticScenario(seed=s, repo_sd=0.5)),
        ("random walk sd 0.3/version", lambda s: StaticScenario(seed=s, walk_sd=0.3)),
    ]
    return _sweep(seeds, grid)


def _learning_row(label: str, results: Sequence[LearningResult]) -> list[str]:
    return [
        label,
        _ms(r.drift_per_1k_steps for r in results),
        _ms(r.prequential["irt"].log_loss for r in results),
        _ms(r.truth.model_log_loss - r.truth.oracle_log_loss for r in results),
        _ms(r.prequential["irt"].ece for r in results),
        _ms(r.truth.mae for r in results),
        _ms(r.filtered_gain_rmse for r in results),
        _ms(r.final_gain_rmse for r in results),
    ]


LEARNING_HEADER = [
    "setting",
    "drift / 1k steps",
    "LL (prequential)",
    "LL - oracle",
    "ECE",
    "MAE vs truth",
    "RMSE Δθ filtered",
    "RMSE Δθ final",
]

TAUS = (0.05, 0.25, 0.5, 1.0, 2.0, 4.0)


def section_tau(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """Random-walk scale vs true drift rate and version spacing (linear ability schedule)."""
    out: list[dict[str, Any]] = []
    rows = []
    for drift in (0.0, 1.0, 3.0, 6.0):
        for spacing in (1, 10, 100):
            versions = 25
            thetas = [-1.0 + drift * spacing * i / 1000.0 for i in range(versions)]
            if thetas[-1] > 2.0:  # keep pass rates away from 1: cap the total gain at 3 logits
                continue
            for tau in TAUS:
                results = [
                    run_learning(
                        LearningScenario(
                            seed=s,
                            curve=ScheduledCurve(thetas=thetas),
                            versions=versions,
                            steps_per_version=spacing,
                            difficulty=_cfg(tau_per_1k_steps=tau),
                        )
                    )
                    for s in seeds
                ]
                label = f"drift {drift}, Δ={spacing}, tau={tau}"
                out += [{"label": label, **r.model_dump(mode="json")} for r in results]
                rows.append(_learning_row(label, results))
                print(f"  {label}", file=sys.stderr)
    return out, _table(LEARNING_HEADER, rows)


def section_learning(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """TrainingCurve students (fast and slow learners), prequential, IRT vs baselines."""
    out: list[dict[str, Any]] = []
    rows = []
    base_rows = []
    curves = {
        "fast (scale 150)": TrainingCurve(theta0=-1.0, gain=2.0, scale=150.0, transfer=0.7),
        "slow (scale 1500)": TrainingCurve(theta0=-1.0, gain=2.0, scale=1500.0, transfer=0.7),
    }
    for name, curve in curves.items():
        for tau in TAUS:
            results = [
                run_learning(
                    LearningScenario(seed=s, curve=curve, difficulty=_cfg(tau_per_1k_steps=tau))
                )
                for s in seeds
            ]
            label = f"{name}, tau={tau}"
            out += [{"label": label, **r.model_dump(mode="json")} for r in results]
            rows.append(_learning_row(label, results))
            if tau == DifficultyConfig().priors.tau_per_1k_steps:
                for pred in ("irt", "logistic_n", "empirical", "beta"):
                    base_rows.append(
                        [
                            f"{name}: {pred}",
                            _ms(r.prequential[pred].log_loss for r in results),
                            _ms(r.prequential[pred].brier for r in results),
                            _ms(r.prequential[pred].ece for r in results),
                            _ms(r.zero_variance[pred]["accuracy"] for r in results),
                        ]
                    )
            print(f"  {label}", file=sys.stderr)
    md = _table(LEARNING_HEADER, rows)
    md += "\n\nAt the default tau:\n\n" + _table(
        ["predictor", "LL", "Brier", "ECE", "ZV-group acc."], base_rows
    )
    return out, md


def section_teacher(seeds: Sequence[int]) -> tuple[list[dict[str, Any]], str]:
    """Stub teacher (band + Thompson) vs uniform at equal rollout budget."""
    out: list[dict[str, Any]] = []
    rows = []
    curve = TrainingCurve(theta0=-1.0, gain=2.0, scale=150.0, transfer=0.7)
    for label, world_cfg in (
        ("6 repos x 40 units, b0 = 0", WorldConfig(n_repos=6, units_per_repo=40)),
        (
            "6 repos x 40 units, b0 = 1 (hard pool)",
            WorldConfig(n_repos=6, units_per_repo=40, b0=1.0),
        ),
    ):
        by_strategy: dict[str, list[Any]] = {"uniform": [], "band": []}
        for s in seeds:
            for strategy in ("uniform", "band"):
                with tempfile.TemporaryDirectory() as tmp:
                    ws = create_synthetic_workspace(
                        Path(tmp) / "ws",
                        world_cfg.model_copy(update={"seed": s}),
                        config={"resources": {"local_cache_dir": str(Path(tmp) / "cache")}},
                    )
                    with ws:
                        student = SimulatedStudent(
                            load_world(ws), StudentConfig(seed=s, curve=curve)
                        )
                        stats = run_curriculum(
                            ws,
                            student,
                            strategy,
                            CurriculumConfig(steps=30, seed=s, steps_per_version=10),
                        )
                by_strategy[strategy].append(stats)
                out.append({"label": label, "seed": s, **stats.model_dump(mode="json")})
        for strategy, stats_list in by_strategy.items():
            rows.append(
                [
                    f"{label}: {strategy}",
                    str(stats_list[0].rollouts),
                    _ms(x.zero_variance_share for x in stats_list),
                    _ms(x.all_fail_share for x in stats_list),
                    _ms(x.all_pass_share for x in stats_list),
                    _ms(x.true_in_band_share for x in stats_list),
                    _ms(x.mean_true_pass for x in stats_list),
                    _ms(x.theta_end - x.theta_start for x in stats_list),
                ]
            )
        print(f"  {label}", file=sys.stderr)
    md = _table(
        [
            "world: strategy",
            "rollouts",
            "zero-variance groups",
            "all fail",
            "all pass",
            "true p in band",
            "mean true p",
            "true θ gain",
        ],
        rows,
    )
    return out, md


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--section", action="append", choices=SECTIONS)
    args = parser.parse_args()
    seeds = list(range(1, args.seeds + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    runners = {
        "static": section_static,
        "hyper": section_hyper,
        "misspec": section_misspec,
        "tau": section_tau,
        "learning": section_learning,
        "teacher": section_teacher,
    }
    for name in args.section or SECTIONS:
        print(f"[{name}]", file=sys.stderr)
        data, md = runners[name](seeds)
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        (args.out / f"{name}.md").write_text(md + "\n")
        print(f"## {name}\n\n{md}\n")


if __name__ == "__main__":
    main()
