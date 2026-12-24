# 13 — Evaluation plan, calibration targets, budget

How we will show the tool works, in order of cost. Decisions: [D-14](00-vision-and-decisions.md#d-14),
[D-15](00-vision-and-decisions.md#d-15), [D-16](00-vision-and-decisions.md#d-16).

## 1. Calibration targets (profiles)

| Role | Profile | Notes |
|---|---|---|
| Calibration proxy (main) | Qwen3.8-27B via OpenRouter, mini-swe-agent | Cheapest per rollout (~$0.14) with a large context ([S3](spikes/S3-models-and-pricing.md)) |
| Small student | Qwen3-14B via OpenRouter, mini-swe-agent | ~41K context; cheaper to fine-tune for the GPU pilot |
| Trained-baseline reference (later) | SERA-14B (Ai2) | Same base, already SWE-tuned; for the GPU pilot comparison |
| Second profile | Claude Haiku 5.5 in Claude Code | $0.10/$0.50 per M tokens ≤100K prompt; $0.50/$2.50 beyond (verify) |
| Showcase | Claude Sonnet 5.5 in Claude Code | Sparingly; reproduces "pass@3 = 0 for a frontier model" style results |
| Stand-in checkpoint ladder (D-16) | e.g. Qwen3-14B → Qwen3.8-27B → Haiku 5.5 → Sonnet 5.5 (few) | Successive `policy_version`s emulating an improving student; exact list after hosting check |

Rules: no local models; free tiers only for smoke tests (their daily token/request limits are below one long rollout).

## 2. Budget

Target < $50/month, hard max $100/month for rollouts and build-time LLM. Rough rollout cost $0.05–0.20 (cheap
models, with caching where available) ⇒ 250–1,000 rollouts/month. Levers: difficulty-model screening before
rollouts, sequential stopping, step/context caps for calibration, small groups during calibration (4), start with 2
repos, cache everything. Every experiment below has a cost estimate produced by `envloom cost` before it runs.

**Cost model v0** [DEFAULT] ([11 §4.1](11-quality-and-reports.md#cost-dry-run)): per rollout, low = largest usage in
the S3 smoke test (60K input / 5.6K output tokens), high = the S3 planning assumption (1.5M input / 25K output, no
caching). With the packaged prices (2026-11-30, verify) that is ≈ $0.015–$0.14 per Qwen3.8-27B rollout and
≈ $0.003–$0.16 per Haiku 5.5 rollout, so the $50 target buys ≥ 350 rollouts at the high end. Example:
`envloom cost estimate --profile profiles/qwen3.8-27b.yaml --tasks 50 --rollouts 4 --budget 50` (≈ $2.9–$27.8).
Re-measure on realistic bugfix variants in Phase 1 and update `cost_defaults.yaml`.

## 3. Experiments

### E0 — Pipeline correctness (free)
Unit tests + fixtures; gates on all 10 repos; determinism (rebuild twice ⇒ identical task IDs); replay tests.

### E1 — Simulated students (free) <a id="sim"></a>
`envloom.sim` generates synthetic ground truth: unit difficulties from a feature model, a student whose θ follows a
learning curve that depends on which tasks it trains on (e.g. θ increases with the number of mixed-outcome groups
trained on, with diminishing returns and repo-specific transfer). Measure:
- difficulty-model recovery (correlation of `b_u`, θ), calibration;
- teacher: fraction of zero-variance groups, coverage, simulated learning speed vs baselines (uniform, MoPPS-style
  Beta + Thompson, GRESO-style skipping, fixed ladder/easy-first).
Also used for hyperparameter sensitivity.

#### `envloom.sim` public API (E-01, E-02) [DEFAULT, Phase 2]

- **Ground truth.** `SimWorld.generate(WorldConfig(seed, n_repos, units_per_repo, ...))` returns synthetic repo
  profiles (`synthetic://` sources, status `accepted`), validated units of family `synthetic` with features
  (`size`, `complexity`, `n_tests`, `op`, `hidden`; some units share a function, hence an exclusivity key) and
  `world.truth: GroundTruth` (feature weights, every `b_u`, repo offsets `ρ`, σ's, `λ`, knob effects, regression
  model). By default the success model is exactly [06 §2](06-difficulty-model.md)
  with its default hyperparameters; knob effects (`hint_level` +0.6, `stated_count` +0.3, `decoys` −0.4 per
  step) and `λ = 0.3` are illustrative. `Misspecification(discrimination_sd, interaction_sd,
  feature_nonlinearity, load_shape, n_skills)` departs from it for robustness tests. Per-task residuals are keyed
  by variant ID.
- **Students.** `SimulatedStudent(world, StudentConfig(seed, curve, walk_sd, repo_sd, skill_sd, reward_mode,
  infra_error_rate))` with `curve` one of `FixedCurve(theta)`, `ScheduledCurve(thetas)` (one per version) or
  `TrainingCurve(theta0, gain, scale, transfer, signal)`: ability `theta0 + gain·(1 − exp(−E/scale))` with
  experience `E_repo = transfer·N_all + (1 − transfer)·N_repo`, where N counts trained groups with mixed outcomes
  (or `4·var(rewards)` with `signal="variance"`). `rollouts(spec_or_task, n, policy_version=, group_id=,
  is_eval_only=)` and `run(targets, group_size)` return schema-valid `RolloutResult`s (per-unit outcomes,
  regressions, binary or fraction reward, optional injected infra errors). `train(results)` accumulates
  experience (infra errors and eval-only rollouts ignored); `advance()` starts version `<name>-v<i+1>`, which
  absorbs it; older versions stay usable (D-19). Truth for metrics: `true_theta(version, repo_id)` (`repo_id=None`:
  mean over repos), `version(v)` (experience, walk), `pass_probability(target, version)` and
  `unit_success_probability(...)` (η integrated by Gauss–Hermite quadrature, 48 nodes).
- **Task IDs.** A variant spec's rollouts carry the ID its stub task would get (`stub_task_id(spec)`), so results
  from specs and from materialized tasks agree.
- **Synthetic workspace.** `create_synthetic_workspace(location, world, config=, storage=, catalog=)` initializes
  an ordinary workspace with only the `synthetic` family enabled (`teacher.families_mix: {synthetic: 1.0}`),
  stores the world config in `families.synthetic.world`, writes `repos/<id>/profile.json`, upserts the repos as
  accepted and builds pools through the normal asset-build path. `load_world(ws)` regenerates the truth.
  `Workspace.sample_specs("synthetic", ...)` works unchanged. Stub tasks: `materialize_synthetic(ws, spec)`
  writes `instruction.md`, `task.toml`, `tests/sim.json` and a `tests/test.sh` that only reports that the task is
  simulated, with gates off (the common gates need a repository image). The `synthetic` family is registered
  through the `envloom.families` entry point and only accepts `synthetic://` repositories.
- **Determinism.** All draws use `envloom.seeding` scopes (`sim/world/...`, `sim/<student>/rollout/<rollout_id>`);
  rollout and group IDs are sequential per student, so the same seeds and call sequence give byte-identical
  results.

#### E1 results (2026-12-10, [spike](spikes/E1-simulated-students.md))

Runner: `envloom.sim.experiments` (`run_static`, `run_learning`), stub teacher `envloom.sim.curriculum`
(`run_curriculum`), sweeps `scripts/e1_simulated_students.py` (3 seeds, free). Headlines:
- **Recovery:** corr(b̂, b) = 0.95, θ differences between versions within 0.13 logits (6 repos × 40 units,
  ≈ 7,000 unit observations).
- **Calibration, unbuilt variants:** log loss 0.353 vs oracle 0.343, logistic-on-n 0.450, empirical 0.490, Beta
  0.693; ECE 0.021; zero-variance groups anticipated 82% of the time (baselines ≤ 63%).
- **Held-out repo:** ECE 0.032 from the feature prior alone and 0.053 after 16 observations (E2's ≤ 0.1
  criterion met on simulation); 16 observations on 4 tasks barely move the repo offset, 64 clearly help.
- **Sensitivity:** `τ` is the only hyperparameter that matters; the old default 0.05 pinned the ability chain
  (θ off by 0.8–1.2 logits for a learning student), so the default is now **`τ = 1.0` per 1k steps**. Quadrature
  nodes 4–32 are indistinguishable, so the default is now **8**. Calibration stays at ECE ≤ 0.02 (unbuilt) under
  2PL discriminations, pairwise interactions, a non-linear feature effect, other load shapes, several skills and
  per-repo abilities; strong interactions cost the most.
- **Stub teacher vs uniform** (equal budget, 3,840 rollouts): zero-variance groups 10% vs 48% (hard pool 15% vs
  71%); the simulated student gains 1.77 vs 1.41 logits.

### E2 — Predicting unbuilt variants (≈ $20–40)
On 2–3 repos: run a designed set of variants (random unit subsets, n from 1 to ~12, with knob variations) with 2 cheap
profiles, 4 rollouts each. Fit on a subset of units/variants; predict held-out variants and held-out repos. Metrics:
log loss, Brier, ECE vs baselines (per-n average; logistic on n; per-task Beta). **Success criterion:** IRT
composition beats baselines on held-out variants and gives usable predictions (ECE ≤ 0.1) on a held-out repo after
≤ 16 observations from it.

**Prepared (2026-12-24), not yet run.** `scripts/e2_unbuilt_variants.py` (`plan` | `run` | `evaluate` | `fake`):
the design draws `--per-repo` (default 40) bugfix variants per repository with unit counts cycling through 1, 2,
3, 4, 6, 8, 12 (smaller where the pool is short) and one or two knob moves on every second variant, interleaved
across repositories; each profile runs it as one `ws.calibrate` run (resumable, budget split evenly, a wave starts
only if its upper estimate fits). `evaluate` replays the catalog rollouts: held-out variants = a seeded 25% of the
training repositories' variants; held-out repository = its rollouts scored from the feature prior alone and after
its first 16 observations (4 tasks x 4 rollouts); predictors: IRT (one new chain per profile, no global prior) vs
per-n average, logistic on n and per-task Beta. Example profiles: `scripts/e2_profiles.example.json`
(qwen/qwen3-14b and anthropic/claude-haiku-5.5 via OpenRouter). Estimated cost of the default plan (960
rollouts): $3.8 (low, smoke-test token use) to $167 (high, 50 steps x 30K-token prompts), so run it with
`--budget-usd 40`. The `fake` mode ran the whole pipeline free on two copies of minilib (168 rollouts, ~2 min);
its scripted outcomes depend on a hash of the task text, not on units, so its metrics only show that the
pipeline works.

### E3 — Stand-in checkpoint ladder session (≈ $30–60)
Run an online session where `advance` moves through the stand-in ladder (each "version" serves a fixed number of
proposals). The "trainer" is our runner. Compare with uniform sampling and a MoPPS-style baseline at equal rollout
budget: share of zero-variance groups, prediction calibration across versions (staleness handling), repo coverage,
holdout gap behaviour. **Success criterion:** substantially fewer zero-variance groups than uniform and at least as
few as the Beta baseline, with better coverage.

### E4 — GPU pilot (later, rented GPUs)
GRPO on Qwen3-14B (LoRA or full) with SkyRL or prime-rl via our adapter. Arms at equal rollout compute: (a) envloom
online teacher; (b) uniform sampling from the same task space; (c) static calibrated packet; (d) an equal-size
SWE-smith-style subset. Evaluate on held-out repos (our tasks), SWE-bench Verified, and an issue-free multi-bug
benchmark (e.g. SWE-sweep or Active-SWE). Baseline reference: SERA-14B.

## 4. Publication note

E1–E3 are cheap and could support a workshop or datasets-track paper (predicting unbuilt variants; online
environment creation at the frontier from real repos). E4 is needed for a main-track claim. Paper is a side goal;
the tool is the main goal.
