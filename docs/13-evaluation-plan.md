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

### E2 — Predicting unbuilt variants (≈ $20–40)
On 2–3 repos: run a designed set of variants (random unit subsets, n from 1 to ~12, with knob variations) with 2 cheap
profiles, 4 rollouts each. Fit on a subset of units/variants; predict held-out variants and held-out repos. Metrics:
log loss, Brier, ECE vs baselines (per-n average; logistic on n; per-task Beta). **Success criterion:** IRT
composition beats baselines on held-out variants and gives usable predictions (ECE ≤ 0.1) on a held-out repo after
≤ 16 observations from it.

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
