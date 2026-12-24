# ruff: noqa: T201  # a command-line script: its output is the report
r"""E2: predicting unbuilt variants on real repositories (docs/13 §E2).

Runs a designed set of bugfix variants (random unit subsets, ``n`` from 1 to 12, with knob
variations) on 2-3 repositories with two cheap profiles, ``--rollouts`` rollouts each, as offline
calibration runs (``Workspace.calibrate`` with a custom design, so materialization, budgets,
resumption and storage are the library's). Then evaluates the difficulty model against the
baselines (per-n average, logistic on n, per-task Beta) on

* **held-out variants**: a deterministic quarter of the training repositories' variants, and
* **a held-out repository**: from the feature prior alone, and after its first ``--holdout-obs``
  rollouts (E2 criterion: ECE <= 0.1 after <= 16 observations).

Usage (paid; ask the owner before spending more than ~$5)::

    # 1. cost dry-run, no model calls
    uv run python scripts/e2_unbuilt_variants.py plan --workspace WS --profiles P.json \
        --repos r-a r-b --holdout-repo r-c
    # 2. run (resumable: rerun the same command), then evaluate
    uv run --env-file .env python scripts/e2_unbuilt_variants.py run --workspace WS \
        --profiles P.json --repos r-a r-b --holdout-repo r-c --budget-usd 40 --out e2-results
    uv run python scripts/e2_unbuilt_variants.py evaluate --workspace WS --profiles P.json \
        --repos r-a r-b --holdout-repo r-c --out e2-results

``fake`` runs the whole pipeline offline and free on two copies of the ``minilib`` fixture with
a scripted OpenAI-compatible server on localhost, then prints the cost estimate of the real plan
for the example profiles (``scripts/e2_profiles.example.json``)::

    uv run python scripts/e2_unbuilt_variants.py fake --out /tmp/e2-fake
"""

import argparse
import contextlib
import itertools
import json
import math
import shutil
import sys
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from envloom.calibration import CalibrationPlan, CalibrationResult, make_calibration_id
from envloom.difficulty.baselines import (
    BetaBaseline,
    EmpiricalRateBaseline,
    IrtPredictor,
    LogisticOnNBaseline,
    TaskPredictor,
)
from envloom.difficulty.replay import (
    AdvanceEvent,
    ObserveEvent,
    ReplayEvent,
    ReplayReport,
    run_replay,
)
from envloom.errors import EnvloomError
from envloom.families.registry import get_family
from envloom.materialize.pipeline import spec_of_task
from envloom.schemas.profile import Pricing, ProfileLimits, TargetProfile
from envloom.schemas.rollout import RolloutResult
from envloom.schemas.variant import VariantSpec
from envloom.seeding import derive_seed, make_rng
from envloom.session.driver import estimate_batch_cost
from envloom.teacher.knobs import KnobSpace
from envloom.workspace import Workspace, WorkspaceCredentials
from envloom.workspace.difficulty import WorkspaceUnitInfo
from envloom.workspace.offline import calibration_policy_version

if TYPE_CHECKING:
    from envloom.runner.base import Runner

FAMILY = "bugfix"
SIZES = (1, 2, 3, 4, 6, 8, 12)
"""Unit counts cycled through per repository (pools too small for a size use the next smaller)."""
TEST_FRACTION = 0.25
EXAMPLE_PROFILES = Path(__file__).with_name("e2_profiles.example.json")
MINILIB = Path(__file__).parents[1] / "tests" / "fixtures" / "repos" / "minilib"


# --------------------------------------------------------------------------- design
class E2Design:
    """A :class:`~envloom.calibration.CalibrationDesign`: ``per_repo`` variants per repository.

    Variant ``i`` of a repository has ``SIZES[i mod 7]`` units (or fewer if the pool is small);
    every second variant gets one or two random knob moves. Repositories are interleaved so a run
    stopped by the budget still covers all of them. Deterministic for the plan's seed.
    """

    def __init__(self, repo_ids: Sequence[str], per_repo: int) -> None:
        """Design over ``repo_ids`` (in this order) with ``per_repo`` variants each."""
        self.repo_ids = list(repo_ids)
        self.per_repo = per_repo

    def select(self, ws: Workspace, plan: CalibrationPlan) -> list[VariantSpec]:
        """The design's specs (``plan.n_tasks`` caps the total)."""
        knobs = KnobSpace(get_family(FAMILY))
        per: dict[str, list[VariantSpec]] = {}
        seen: set[str] = set()
        for repo_id in self.repo_ids:
            out: list[VariantSpec] = []
            for i in range(self.per_repo * 3):
                if len(out) >= self.per_repo:
                    break
                spec = self._one(ws, plan.seed, repo_id, i, knobs)
                if spec is not None and spec.variant_id not in seen:
                    seen.add(spec.variant_id)
                    out.append(spec)
            per[repo_id] = out
        interleaved = [
            s for row in itertools.zip_longest(*per.values()) for s in row if s is not None
        ]
        return interleaved[: plan.n_tasks]

    @staticmethod
    def _one(
        ws: Workspace, seed: int, repo_id: str, i: int, knobs: KnobSpace
    ) -> VariantSpec | None:
        own = derive_seed(seed, "e2", repo_id, str(i))
        for k in sorted((s for s in SIZES if s <= SIZES[i % len(SIZES)]), reverse=True):
            try:
                specs = ws.sample_specs(FAMILY, repo_id, n=1, units_per_task=k, seed=own)
            except EnvloomError:
                continue
            if not specs:
                continue
            spec = specs[0]
            if i % 2 == 1:
                rng = make_rng(own, "knobs")
                values = dict(spec.knobs)
                for _ in range(1 + int(rng.integers(2))):
                    moves = knobs.moves(values)
                    if not moves:
                        break
                    moved = knobs.apply(values, moves[int(rng.integers(len(moves)))])
                    values = moved if moved is not None else values
                spec = VariantSpec.create(
                    repo_id=spec.repo_id,
                    repo_asset_version=spec.repo_asset_version,
                    family=spec.family,
                    family_version=spec.family_version,
                    unit_ids=spec.unit_ids,
                    knobs=values,
                )
            return spec
        return None


# --------------------------------------------------------------------------- plan / run
def load_profiles(path: Path) -> list[TargetProfile]:
    """Target profiles from a JSON list."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [TargetProfile.model_validate(p) for p in data]


def estimate(
    runner: "Runner", profiles: Sequence[TargetProfile], n_tasks: int, rollouts: int
) -> dict[str, tuple[float, float] | None]:
    """(low, high) dollar estimate per profile for ``n_tasks`` x ``rollouts`` rollouts."""
    return {p.profile_id: estimate_batch_cost(runner, p, rollouts, n_tasks) for p in profiles}


def print_estimate(costs: Mapping[str, tuple[float, float] | None], n_tasks: int, r: int) -> None:
    """Print the cost table."""
    print(f"\n## Cost estimate ({n_tasks} tasks x {r} rollouts per profile)\n")
    print("| profile | rollouts | low $ | high $ |")
    print("|---|---|---|---|")
    lo = hi = 0.0
    for pid, cost in costs.items():
        if cost is None:
            print(f"| {pid} | {n_tasks * r} | unknown | unknown |")
            continue
        lo, hi = lo + cost[0], hi + cost[1]
        print(f"| {pid} | {n_tasks * r} | {cost[0]:.2f} | {cost[1]:.2f} |")
    print(f"| **total** | {n_tasks * r * len(costs)} | {lo:.2f} | {hi:.2f} |")


def run_profiles(
    ws: Workspace,
    profiles: Sequence[TargetProfile],
    design: E2Design,
    *,
    rollouts: int,
    budget_usd: float,
    out: Path,
) -> dict[str, CalibrationResult]:
    """One calibration run per profile (resumed from ``out/runs.json``), budget split evenly."""
    runs_path = out / "runs.json"
    runs: dict[str, str] = json.loads(runs_path.read_text()) if runs_path.exists() else {}
    results: dict[str, CalibrationResult] = {}
    n_tasks = design.per_repo * len(design.repo_ids)
    for profile in profiles:
        run_id = runs.setdefault(profile.profile_id, make_calibration_id())
        out.mkdir(parents=True, exist_ok=True)
        runs_path.write_text(json.dumps(runs, indent=2, sort_keys=True))
        job = ws.calibrate(
            profile,
            n_tasks=n_tasks,
            rollouts_per_task=rollouts,
            budget_usd=budget_usd / len(profiles),
            families=[FAMILY],
            repo_ids=design.repo_ids,
            design=design,
            run_id=run_id,
            # The upfront check uses the pessimistic token assumptions; the per-wave check
            # still stops the run before the next wave could exceed the budget.
            force=True,
        )
        result = CalibrationResult.model_validate(job.wait())
        results[profile.profile_id] = result
        print(
            f"{profile.profile_id}: {result.status}, {result.n_rollouts} rollouts "
            f"({result.n_infra_errors} infra errors), ${result.cost_usd:.2f}, "
            f"theta {result.theta_mean}"
        )
    return results


# --------------------------------------------------------------------------- evaluate
class _ChainPredictor(IrtPredictor):
    """Each profile is an unrelated model: start a new chain per policy version."""

    def advance(self, policy_version: str, train_steps: int, parent: str | None = None) -> None:
        """New chain from the population prior."""
        self.model.advance(policy_version, train_steps, new_chain=True)


def _data(
    ws: Workspace, runs: Mapping[str, str]
) -> tuple[dict[str, list[RolloutResult]], dict[str, VariantSpec]]:
    """Rollouts per policy version (in run order) and the built spec of every task."""
    rollouts: dict[str, list[RolloutResult]] = {}
    specs: dict[str, VariantSpec] = {}
    for profile_id, run_id in sorted(runs.items()):
        pv = calibration_policy_version(profile_id)
        rs = [
            r
            for r in ws.catalog.list_rollouts(policy_version=pv)
            if r.rollout_id.startswith(run_id + ".")
        ]
        rs.sort(key=lambda r: r.rollout_id)
        rollouts[pv] = rs
        for tid in sorted({r.task_id for r in rs} - set(specs)):
            task = ws.catalog.get_task(tid)
            spec = spec_of_task(task, ws.catalog.get_units(task.units))
            if spec is not None:
                specs[tid] = spec
    return rollouts, specs


def _predictors(ws: Workspace, seed: int) -> list[TaskPredictor]:
    info = WorkspaceUnitInfo(ws)
    model = ws.difficulty_model(
        seed=derive_seed(seed, "e2", "model"),
        use_global_prior=False,
        publish_events=False,
        auto_refit=False,
    )
    return [
        _ChainPredictor(model),
        EmpiricalRateBaseline(info),
        BetaBaseline(0.9, info),
        LogisticOnNBaseline(info),
    ]


def _replay(
    ws: Workspace,
    seed: int,
    train: Mapping[str, Sequence[RolloutResult]],
    test: Mapping[str, Sequence[RolloutResult]],
    specs: Mapping[str, VariantSpec],
) -> ReplayReport:
    events: list[ReplayEvent] = []
    for pv in sorted(train):
        events.append(AdvanceEvent(pv, 0))
        if train[pv]:
            events.append(ObserveEvent(list(train[pv]), specs))
    split = len(events)
    events.extend(ObserveEvent(list(test[pv]), specs) for pv in sorted(test) if test[pv])
    return run_replay(events, _predictors(ws, seed), split, unit_info=WorkspaceUnitInfo(ws))


def evaluate(
    ws: Workspace,
    runs: Mapping[str, str],
    train_repos: Sequence[str],
    holdout_repo: str | None,
    *,
    holdout_obs: int,
    seed: int,
) -> dict[str, ReplayReport]:
    """The E2 evaluations (module docstring); keys ``variants``, ``repo_prior``, ``repo_<k>``."""
    rollouts, specs = _data(ws, runs)

    def repo_of(r: RolloutResult) -> str | None:
        spec = specs.get(r.task_id)
        return spec.repo_id if spec is not None else None

    reports: dict[str, ReplayReport] = {}
    in_train = {pv: [r for r in rs if repo_of(r) in train_repos] for pv, rs in rollouts.items()}
    # Exactly a TEST_FRACTION of the training repositories' variants (at least one), chosen by
    # a derived random key so the split does not depend on run order.
    vids = sorted({specs[r.task_id].variant_id for rs in in_train.values() for r in rs})
    vids.sort(key=lambda v: float(make_rng(seed, "e2", "split", v).random()))
    test_vids = set(vids[: max(1, math.ceil(TEST_FRACTION * len(vids)))])

    def held_out(r: RolloutResult) -> bool:
        return specs[r.task_id].variant_id in test_vids

    reports["variants"] = _replay(
        ws,
        seed,
        {pv: [r for r in rs if not held_out(r)] for pv, rs in in_train.items()},
        {pv: [r for r in rs if held_out(r)] for pv, rs in in_train.items()},
        specs,
    )
    if holdout_repo is None:
        return reports
    for k in sorted({0, holdout_obs}):
        train: dict[str, list[RolloutResult]] = {}
        test: dict[str, list[RolloutResult]] = {}
        for pv, rs in rollouts.items():
            mine = [r for r in rs if repo_of(r) == holdout_repo]
            # The first k rollouts in run order: whole groups of the first tasks run.
            train[pv] = in_train[pv] + mine[:k]
            seen = {r.task_id for r in mine[:k]}
            test[pv] = [r for r in mine[k:] if r.task_id not in seen]
        reports["repo_prior" if k == 0 else f"repo_{k}"] = _replay(ws, seed, train, test, specs)
    return reports


def report_markdown(reports: Mapping[str, ReplayReport], holdout_obs: int) -> str:
    """Markdown tables and the E2 success criterion."""
    lines: list[str] = []
    for name, rep in reports.items():
        lines += [
            f"\n### {name} ({rep.n_train_rollouts} train / {rep.n_test_rollouts} test rollouts)\n",
            "| predictor | log loss | Brier | ECE |",
            "|---|---|---|---|",
        ]
        for pname, pr in rep.predictors.items():
            t = pr.task
            lines.append(f"| {pname} | {t.log_loss:.3f} | {t.brier:.3f} | {t.ece:.3f} |")
    variants = reports["variants"].predictors
    if reports["variants"].n_test_rollouts:
        base = min(v.task.log_loss for k, v in variants.items() if k != "irt")
        beats = variants["irt"].task.log_loss < base
        lines.append(f"\nIRT beats the best baseline on held-out variants: {beats}")
    else:
        lines.append("\nNo held-out variant was run.")
    key = f"repo_{holdout_obs}" if holdout_obs else "repo_prior"
    if key in reports:
        ece = reports[key].predictors["irt"].task.ece
        lines.append(f"Held-out repo ECE after {holdout_obs} observations: {ece:.3f} (<= 0.1)")
    return "\n".join(lines) + "\n"


def write_reports(out: Path, reports: Mapping[str, ReplayReport], holdout_obs: int) -> str:
    """Write ``report.json`` and ``report.md`` under ``out``; return the Markdown."""
    out.mkdir(parents=True, exist_ok=True)
    body = {k: v.model_dump(mode="json") for k, v in reports.items()}
    (out / "report.json").write_text(json.dumps(body, indent=2, sort_keys=True))
    md = report_markdown(reports, holdout_obs)
    (out / "report.md").write_text(md)
    return md


# --------------------------------------------------------------------------- fake mode
@contextlib.contextmanager
def _fake_server(reply: Callable[[list[dict[str, str]]], str]) -> Iterator[str]:
    """A scripted OpenAI-compatible chat server on localhost; yields its base URL."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps(
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply(body["messages"])},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _bash(command: str) -> str:
    return f"Running a command.\n\n```bash\n{command}\n```\n"


class _ScriptedPolicy:
    """Restores the clean sources on some tasks (by a CRC of the task text), quits on the rest."""

    def __init__(self) -> None:
        self.forks: list[Path] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        if any(m["role"] == "assistant" for m in messages) or not self.forks:
            return _bash("echo ENVLOOM_SUBMIT")
        task_text = "".join(m["content"] for m in messages if m["role"] == "user")
        if zlib.crc32(task_text.encode()) % 3 == 0:
            return _bash("echo ENVLOOM_SUBMIT")
        fork = self.forks[0]
        return _bash(f"cp -R {fork}/src/. src/ && echo restored")


def _fake_config(tmp: Path, base_url: str) -> dict[str, Any]:
    return {
        "seed": 5,
        "resources": {"local_cache_dir": str(tmp / "cache")},
        "backends": {"sandbox": {"kind": "unsafe_local"}, "sinks": []},
        "onboarding": {"flaky_reruns": 2},
        "llm": {"providers": {"fake": {"api_key_env": "E2_FAKE_KEY", "base_url": base_url}}},
        "runner": {"max_concurrency": 4, "command_timeout_s": 60},
        "families": {
            "bugfix": {
                "llm": {"grounding_judges": {"enabled": False}, "naturalize": {"enabled": False}},
                "assets": {"max_functions": 6, "max_candidates_per_function": 3},
                "allow_ungrounded_hidden": True,
            },
            "testwrite": {"enabled": False},
            "reconstruct": {"enabled": False},
        },
    }


def run_fake(out: Path, per_repo: int, rollouts: int, holdout_obs: int) -> None:
    """The whole pipeline, free and offline, on two copies of minilib with a scripted model."""
    policy = _ScriptedPolicy()
    with tempfile.TemporaryDirectory(prefix="e2-fake-") as tmp_s, _fake_server(policy) as url:
        tmp = Path(tmp_s)
        refs = []
        for name in ("minilib-train", "minilib-holdout"):
            shutil.copytree(MINILIB, tmp / name)
            refs.append(str(tmp / name))
        creds = WorkspaceCredentials(inference_api_keys={"fake": "sk-fake-e2"})
        ws = Workspace.init(tmp / "ws", config=_fake_config(tmp, url), credentials=creds)
        try:
            onboard = ws.onboard(refs, visibility="public").wait()
            assert isinstance(onboard, dict), onboard
            repo_ids = [str(r) for r in onboard["repo_ids"]]  # type: ignore[union-attr]
            if len(set(repo_ids)) < 2:
                raise SystemExit(f"expected two repositories, got {repo_ids}")
            ws.accept(repo_ids)
            ws.build_assets([FAMILY]).wait()
            policy.forks = [Path(ws.storage.materialize(f"repos/{repo_ids[0]}/fork"))]
            profiles = [
                TargetProfile(
                    profile_id=f"fake-{i}@envloom-bash",
                    agent="envloom-bash",
                    model=f"fake/model-{i}",
                    provider="fake",
                    endpoint=url,
                    limits=ProfileLimits(max_steps=3, timeout_s=300),
                    pricing=Pricing(input_per_mtok=0.01, output_per_mtok=0.02),
                )
                for i in (1, 2)
            ]
            design = E2Design(repo_ids, per_repo)
            results = run_profiles(
                ws, profiles, design, rollouts=rollouts, budget_usd=10.0, out=out
            )
            runs = {pid: r.run_id for pid, r in results.items()}
            reports = evaluate(ws, runs, repo_ids[:1], repo_ids[1], holdout_obs=holdout_obs, seed=5)
            print(write_reports(out, reports, holdout_obs))
            real = load_profiles(EXAMPLE_PROFILES)
            n_real = 40 * 3
            print_estimate(estimate(ws.rollout_runner(), real, n_real, 4), n_real, 4)
        finally:
            ws.close()


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("command", choices=("plan", "run", "evaluate", "fake"))
    ap.add_argument("--workspace", type=Path)
    ap.add_argument("--profiles", type=Path, default=EXAMPLE_PROFILES)
    ap.add_argument("--repos", nargs="*", default=[], help="training repositories")
    ap.add_argument("--holdout-repo")
    ap.add_argument("--per-repo", type=int, default=40, help="variants per repository")
    ap.add_argument("--rollouts", type=int, default=4, help="rollouts per variant and profile")
    ap.add_argument("--holdout-obs", type=int, default=16)
    ap.add_argument("--budget-usd", type=float, help="total budget over all profiles")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("e2-results"))
    args = ap.parse_args(argv)
    if args.command == "fake":
        run_fake(args.out, min(args.per_repo, 14), args.rollouts, args.holdout_obs)
        return 0
    if args.workspace is None or not args.repos:
        ap.error("--workspace and --repos are required")
    repos = list(args.repos) + ([args.holdout_repo] if args.holdout_repo else [])
    design = E2Design(repos, args.per_repo)
    profiles = load_profiles(args.profiles)
    ws = Workspace.open(args.workspace)
    try:
        if args.command == "plan":
            n = args.per_repo * len(repos)
            print_estimate(
                estimate(ws.rollout_runner(), profiles, n, args.rollouts), n, args.rollouts
            )
        elif args.command == "run":
            if args.budget_usd is None:
                ap.error("run needs --budget-usd")
            run_profiles(
                ws,
                profiles,
                design,
                rollouts=args.rollouts,
                budget_usd=args.budget_usd,
                out=args.out,
            )
        else:
            runs = json.loads((args.out / "runs.json").read_text())
            reports = evaluate(
                ws,
                runs,
                args.repos,
                args.holdout_repo,
                holdout_obs=args.holdout_obs,
                seed=args.seed,
            )
            print(write_reports(args.out, reports, args.holdout_obs))
    finally:
        ws.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
