# 06 — Difficulty model

The difficulty model answers one question for the teacher: **for policy version _v_, what is the distribution of
reward for variant spec _s_ — including specs that have never been built or run?** It learns from rollout
results (online from the trainer, offline from calibration runs). Decision: [D-07](00-vision-and-decisions.md#d-07).

## 1. Why this design

| Requirement | How the model meets it |
|---|---|
| Predict unbuilt variants (on-demand creation) | Task = set of units; predict from per-unit difficulties + composition |
| Robust to staleness (policy keeps changing) | One ability θ per policy version; old observations still inform unit difficulty `b_u` |
| One rollout should update many predictions | Updating θ_v shifts every task's prediction |
| Dense data | Per-unit outcomes are observed even in failed rollouts |
| New repos are not cold | Hierarchical prior: `b_u` predicted from unit features + repo offset, learned across repos and sessions |
| Works for opaque tasks | Per-task discounted Beta fallback (§7) |
| Cheap | numpy/scipy; sparse MAP + Laplace; online updates in milliseconds |

Background: item response theory (IRT), as used for benchmark compression (e.g. tinyBenchmarks), but here applied
to **generated, composable** items with **one ability per training checkpoint**. Prompt-level online predictors
(MoPPS Beta-Bernoulli, GRESO temporal consistency) are subsumed as fallbacks/baselines.

## 2. Model (v1) [DECIDED structure; DEFAULT hyperparameters]

Notation: unit `u`, policy version `v`, rollout `r` on spec `s` with unit set `U_s` (size `n_s`) and knobs `k_s`.

### 2.1 Unit success
```
logit q(u, v, s, r) = θ_v − b_u + β_f · φ_f(k_s) − λ_f · g(n_s) + c_{t(s)} + η_r
```
- `θ_v` — ability of policy version `v` (scalar in v1; see §8 for multi-skill).
- `b_u` — difficulty of unit `u`.
- `β_f · φ_f(k_s)` — knob effects for family `f` (e.g. hint level, stated count). Sign-constrained to match the
  family's declared knob directions (softplus parameterization), which enforces monotonicity in knobs.
- `λ_f · g(n)` — **load term**: each unit is harder to find when there are more of them (attention dilution,
  budget exhaustion). `g(n) = log n` [DEFAULT]; `λ_f ≥ 0`.
- `c_t` — per-task residual (instruction wording, unusual interactions), `c_t ~ N(0, σ_c²)`, shared across versions.
- `η_r` — **rollout effect**, `η_r ~ N(0, σ_η²)`: correlation among units in the same rollout (an agent that
  explores thoroughly finds many; one that stops early finds few). This is what makes task-level pass rates not
  simply the product of marginals.

### 2.2 Task reward (composition, [04 §4](04-family-interface.md#4-composition-rules))
For rule `all` (bugfix binary):
```
P(pass | v, s) = P(no regression | v, s) · ∫ Π_{u∈U_s} σ(θ_v − b_u + β·φ − λ g(n_s) + c_t + η) · N(η; 0, σ_η²) dη
```
The integral is computed with Gauss–Hermite quadrature (8 nodes [DEFAULT]; 16 before E1, which found no
difference between 4 and 32 nodes, [E1 §7](spikes/E1-simulated-students.md)). Regressions:
`logit P(no regression) = γ_0 + γ_v·θ_v − γ_n·g(n_s) + γ_d·decoys` (small logistic sub-model).
For rule `fraction`: expected reward = mean of marginals; full distribution = mixture over η of Poisson-binomials.
For `opaque`: single unit with `b_task`.

`Prediction.p_mean` is the probability of **full success** (every unit solved, plus no regressions for rule
`all`); `reward_mean`/`reward_var` follow the family's composition rule (for `fraction`, the mean and variance
of the solved fraction) [DEFAULT]. The regression sub-model applies to rule `all` only; `γ_v, γ_n ≥ 0`
(softplus) keep it monotone, and the decoy term generalizes to all knob features (`γ_k·φ(k)`) [DEFAULT].

### 2.3 Priors
```
θ_{v0}        ~ N(μ_0, s_0²)                      # μ_0 from offline calibration of that model, else population prior
θ_{v_{i+1}}   ~ N(θ_{v_i} + δ·Δ_i, τ²·Δ_i)        # random walk over training steps Δ_i between versions; δ ≥ 0 optional drift
b_u           ~ N(w_f · x_u + ρ_{repo(u)}, σ_b²)  # x_u = unit features (05 §1.3); ρ = repo offset
ρ_repo        ~ N(0, σ_ρ²)
w_f, β_f, λ_f, γ ~ weak Gaussian priors
```
Defaults: `s_0 = 1.5, τ = 1.0 per 1k steps (tunable), σ_b = 1.0, σ_ρ = 0.7, σ_c = 0.3, σ_η = 1.0`. Hyperparameters
are fixed in v1 and checked by sensitivity analysis on simulated and real data; type-II ML estimation is [LATER].
`τ` was 0.05 until E1 ([spike](spikes/E1-simulated-students.md)), which showed that it pins every version's ability
to the first one's once versions are more than a few steps apart; `τ = 1.0` is near-optimal for drifts of 0–6
logits per 1k steps and version spacings of 1–100 steps, and a too-large `τ` costs far less than a too-small one
(it only decouples versions). The other defaults sit in E1's flat region.

Versions from **unrelated** models (offline profiles, e.g. Haiku vs Qwen) are separate chains with the population
prior; versions within one training run form a random-walk chain. A user MAY declare `parent_version` links
(e.g. resume from a checkpoint).

### 2.4 Observations used
- Per-unit outcomes from `units.json` (`solved/unsolved`; `error` dropped).
- Regression counts.
- Binary/fraction rewards are deterministic functions of the above for our families, so they add no extra
  likelihood; for opaque tasks the reward is the observation.
- Rollouts with `infra_error` are **excluded** ([D-18](00-vision-and-decisions.md#d-18)).
- Eval-only probes (`is_eval_only`) are the cleanest data, but **online sessions do not pass them to the model**
  [DEFAULT, deviation settled at Phase 3 integration; `envloom.session.engine.LEARN_FROM_EVAL_ONLY = False`]. The
  teacher's overfitting detector ([07 §5](07-teacher-sampler.md#overfitting-detector)) measures the train/holdout
  gap as the offset of probe outcomes from predictions that know nothing about the held-out repos and modules.
  A model that learns from probes absorbs that offset into the held-out repo offsets `ρ` (§2.3) at every probe
  round. A prequential variant (the teacher stores each probe's prediction before any of its results is
  observed, and the model then learns from them) was tried and rejected: on the detector test world (6 repos, one
  held out, no transfer), the measured gap stayed within ±0.5 logits around zero with no trend while the true
  gap grew from 0 to 1.4 logits, so exploration never widened; without probe learning the estimates track the
  gap and the detector fires. Probe results still reach the teacher, the catalog, the event log and the
  session's calibration report (`status().holdout`). Offline fits (calibration, `envloom.difficulty.replay`) use
  every observation. Revisit if the detector gets its own holdout-blind estimator.

## 3. Inference

**Online update** (every `report` batch, milliseconds):
1. Newton/Laplace update of the current `θ_v` given fixed `b`, `c`, and the batch (1-D).
2. Assumed-density-filtering update of each touched `b_u` and `c_t` (diagonal Gaussian), integrating `η_r` by quadrature.

**Periodic refit** (every `difficulty.refit_every_unit_obs` [DEFAULT 2,000 unit-observations] and on `advance`):
MAP over all parameters with L-BFGS on the sparse objective; diagonal (or block-diagonal for θ chain) Laplace
covariance for uncertainty. Warm-started from the previous solution. Runs in a background thread; the online
state is swapped atomically. All refits are logged (`model_updated`) with metrics. In v1 `IrtModel.refit()` is
synchronous and the model is not thread-safe; a session that wants a background refit runs it on a copy
restored from `state_dict()` and swaps it in [DEFAULT].

**Posterior samples** for Thompson sampling: draw `θ_v` and the relevant `b_u`, `c_t` from their Gaussians (and
hyperparameter point estimates), then compute predictions. One sample per proposal call is shared across all
candidates (correlated sampling, as in Thompson sampling for structured bandits).

Scale target: 10⁵ units, 10⁷ unit-observations, refit < 60 s on a laptop CPU.

## 4. Monotonicity <a id="monotonicity"></a>

Guaranteed by structure: adding a unit multiplies the success integrand by a factor < 1 and increases the load
term, so a superset is never predicted easier than its subset; knob effects are sign-constrained. One rollout on a
variant therefore informs all nested siblings. Empirical violations (a superset observed easier) are tracked as a
diagnostic, not forced away.

## 5. Features and the improving predictor ([D-21](00-vision-and-decisions.md#d-21))

The feature weights `w_f` and repo-offset distribution are **workspace-global**: they are refitted across all
sessions and calibration runs in the workspace and stored as `difficulty/global_prior.json`. New sessions and new
repos start from these, so the predictor gets cheaper (fewer rollouts wasted) over time. Features per family come
from `Family.unit_features` (bugfix: operator, observability, function size/complexity, publicness, callers,
killing-test counts, doc source, missing-behavior flag, optional probe score).

[LATER] a learned (e.g. gradient-boosted or small neural) prior over richer features, including code embeddings.

**Scope [DEFAULT] (E-03, E-04 in [17 §6](17-extensibility-and-embedding.md)).** `difficulty/global_prior.json` is a key
in the workspace's own storage, so it lives under the workspace location (prefix) like every other key and is read
and written only through the workspace's `Storage`. It never crosses workspaces: there is no process-wide or
machine-wide prior, and nothing is shared between workspaces on the same store. A prior from elsewhere enters a
workspace only through an explicit import (below).

### 5.1 Prior export / import file [DEFAULT format; LATER feature] <a id="prior-export"></a>

A later `ws.export_prior(path)` / `ws.import_prior(path)` moves what was learned about *a kind of policy* between
workspaces, without moving anything about the code. Format (`prior-export.json`, canonical JSON, versioned):

```json
{
  "schema_version": 1,
  "kind": "envloom.difficulty_prior",
  "base_model": "qwen/qwen3-14b",
  "harness": "mini-swe-agent",
  "tool_version": "envloom@0.2.0",
  "families": {
    "bugfix": {"family_version": "1", "feature_weights": {"operator=cmp_swap": -0.31, "fn_loc": 0.12}}
  },
  "repo_offset": {"mean": 0.0, "sd": 0.8},
  "counts": {"observations": 12000, "policy_versions": 14}
}
```

- **Keyed by `(base_model, harness)`.** Import refuses a file whose key differs from the importing workspace's
  target unless forced; the key is recorded in a `prior_imported` event.
- **No per-repo or per-unit data.** Only weights of named, family-level features, the *distribution* of repo
  offsets (not the offsets), and aggregate counts. No repo, unit, task, variant or session IDs, names, paths,
  feature values of individual units, or abilities per policy version. Feature names must come from the
  family's declared feature vocabulary (`Family.unit_features`), so code text cannot leak through them.
- Import sets the workspace's starting prior (as if `global_prior.json` had these weights); the workspace's own
  data then refits it as usual. Export and import are never automatic.

## 6. Calibration metrics (reported, and used as guards)

On held-out observations (time-split: train on events before t, test after t):
- unit-level and task-level **log loss**, **Brier score**, **expected calibration error** with reliability diagrams;
- **zero-variance prediction accuracy**: how well we predict groups with all-pass/all-fail outcomes;
- calibration by group (repo, family, op class, n bucket) to detect structured misfit;
- baselines for comparison: per-task empirical rate; MoPPS-style Beta; logistic on `n` only.

**Guard:** if rolling task-level ECE exceeds `difficulty.max_ece` [DEFAULT 0.1] for a group, the teacher inflates
uncertainty for that group and blends in the Beta fallback (§7) until the next refit fixes it.

## 7. Fallback: per-task discounted Beta <a id="fallback"></a>

For opaque/imported tasks, and as a blended component under misfit:
```
(α_t, β_t) ← (λ^{Δ}·α_t + successes, λ^{Δ}·β_t + failures)
```
with discount `λ` per version step [DEFAULT 0.9] (MoPPS-style staleness handling), initialized by moment-matching
the IRT prediction when available (else Beta(1,1)). Thompson samples from Beta.

## 8. Implementation notes (v1, `envloom.difficulty`) [DEFAULT]

Choices made when implementing `irt_v1`; each may be refined with a recorded reason.

**Inputs.** `observe`/`predict` only see variant specs, so `IrtModel` takes a `UnitInfo` lookup
(`envloom.difficulty.info`): `unit_features(unit_id)` (raw `Family.unit_features`) and `family_meta(family)` →
`FamilyMeta(composition ∈ {all, fraction, opaque}, knob_directions, knob_levels)`. The workspace builds it from
the catalog and the family registry; the difficulty package never imports a concrete family. Unit features are
encoded per unit only (no pool-wide standardization, so adding units never changes other encodings): `bool` →
0/1, numbers → `sign(x)·log(1+|x|)`, strings → one-hot `name=value`, plus an intercept `__bias__`. Knobs: `bool` →
0/1, numbers as-is, strings with declared `knob_levels` → level index, other strings → one-hot with an
unconstrained effect.

**Workspace wiring.** `Workspace.difficulty_model(seed=, reward_modes=, compositions=, use_global_prior=,
publish_events=)` returns an `IrtModel` with the workspace's `difficulty:` config and a `WorkspaceUnitInfo`
(`envloom.workspace.difficulty`): unit records from the catalog, features from `Family.unit_features`, and
`FamilyMeta` from the registered plugin: `composition(reward_mode).name` for the family's default reward mode
(the plugin's first, unless `reward_modes` overrides it), `knob_directions()`, and the level order of every
string knob read from the `Literal` annotation of `knob_schema()` ([04 §5](04-family-interface.md#5-knobs)).
Rule mapping: `all`, `fraction`, `opaque` map to themselves; the thresholded rules `threshold_fraction`
(testwrite's binary reward) and `k_of_n` map to `fraction` (unit-level learning is exact; only `reward_mean`/
`reward_var` describe the solved fraction rather than the threshold event); any other rule maps to `opaque`
with a warning (learned as one item, predicted through the Beta blend), unless `compositions` names a rule.
The global prior is loaded from the workspace's storage when present; `Workspace.save_difficulty_prior(model)`
writes it back. Every online update that learned something and every refit calls `IrtModel(on_report=…)`; the
workspace publishes it as a `model_updated` event (`kind` `online`/`refit`; metrics: the `FitReport` metrics
plus `n_observations` and `duration_s`).

**Priors on population parameters** (sds in `_refit.py`): `w ~ N(w_global, 1)`; signed knob effects
`±softplus(a)`, `a ~ N(−1, 1)` (≈ 0.31 logits per knob unit), unknown-direction effects `~ N(0, 1)`; `λ =
softplus(l)`, `l ~ N(−1, 1)`; regression `γ_0 ~ N(4, 2²)` (P(no regression) ≈ 0.98 before data),
`γ_v, γ_n = softplus(·)` with raw `~ N(−2, 1)`, `γ_k ~ N(0, 1)`. No drift (`δ = 0`). Random-walk variance between
versions is `τ²·Δ/1000 + 10⁻⁴` (the floor keeps `train_steps = 0` well posed).

**Versions.** `advance(v, steps)` chains from the current version by default; `advance(..., new_chain=True,
prior_mean=…, prior_sd=…)` starts an unrelated chain (population prior `N(0, theta0_sd²)` unless an offline
calibration supplies one). Results from a version never advanced start an unrelated chain (logged warning).

**Online update.** Per report batch: 4 damped Newton steps (step clipped to ±1) for each touched `θ_v`, then for
the touched `b_u` (diagonal ADF), then `c_t`; plug-in values for the other parameters. **Refit:** L-BFGS-B on
the exact sparse negative log posterior (analytic gradient, η by Gauss–Hermite), diagonally preconditioned with
an approximate Hessian diagonal, `maxiter 200`; a worse point is never accepted. Observations are stored as
rollouts deduplicated by (version, task, regression flag, unit outcomes) with counts. Laplace variances are
diagonal (the θ chain's prior couplings enter the diagonal only).

**Predictions.** 256 posterior draws per `predict`, with common random numbers derived from the model seed
(θ per version, `b_u` per unit), so predictions are deterministic and a superset is never predicted easier than
its subset draw by draw (§4). An unobserved task's residual is integrated exactly together with η (variance
`σ_η² + σ_c²`). The 90% interval is the 5–95% quantile range of the draws. `predict_many(specs)` and
`IrtPosteriorSample.pass_probabilities(specs, version)` are the batched forms used by the teacher, vectorized over
specs of equal family and size; they also accept unhashed drafts (any object with `variant_id`, `repo_id`,
`family`, `unit_ids`, `knobs`; an unknown `variant_id` such as `""` is an unobserved task) and equal the per-spec
queries up to rounding. `sample(rng)` draws one seed;
every parameter's normal is derived from `(seed, parameter key)`, so a draw is order-independent and shared by
all candidates; it snapshots the parameter means/variances.

**Guard and fallback.** Groups are `repo × family`. Each `observe` first records (prediction made before the
batch, outcome) pairs; a group is flagged when its rolling window (512 pairs, ≥ 100 needed, 10 bins) has ECE >
`max_ece`; refits reset the windows. Flagged groups and opaque tasks blend `p = (1−w)·p_irt + w·p_beta` with
`w = n/(n+4)` for `n` observed rollouts of the task, and report the union of both 90% intervals
(`source = "blend"`). The Beta fallback discounts by `discount^Δ` with `Δ` = number of `advance` steps;
it is initialized by moment-matching the IRT prediction with pseudo-counts clipped to [2, 20].

**Workspace-global prior** (§5, E-04). `IrtModel.export_global_prior()` → `GlobalPrior` (per family: feature
weights, knob/load/regression parameters, unit count; repo-offset mean and sd, repo count), written with
`save_global_prior(storage, prior)` to `difficulty/global_prior.json` and read with `load_global_prior(storage)`.
It contains no repo, unit or task identifiers or per-repo values. The repo-offset sd is
`max(0.1, sqrt(var(ρ̂) + mean Var(ρ)))` once ≥ 3 repos are fitted (else `repo_sd`), and replaces `repo_sd` in
models built with that prior. Exporting overwrites: a session's model was itself initialized from the previous
prior, so its fit already includes it.

**Evaluation.** `envloom.difficulty.metrics` (log loss, Brier, ECE, reliability bins, zero-variance accuracy,
by-group calibration), `envloom.difficulty.baselines` (per-task empirical rate, MoPPS-style Beta, logistic on `n`)
and `envloom.difficulty.replay.run_replay` (time split: train events → refit → score test events; optional
prequential mode) implement §6 for E1/E2.

**Measured scale** (laptop CPU, 16 nodes before the E1 change to 8, `tests/difficulty/test_slow.py`, 2026-12-10): 10⁵ units and 10⁶ unit
observations: cold refit ≈ 32 s (73 iterations), warm refit ≈ 2.4 s; `observe` of 256 rollouts ≈ 40 ms; `predict`
≈ 0.35 ms. At the 10⁷ target (2·10⁶ stored rollouts, run once with a
scratch script, part of the time concurrent with the test suite): cold refit from priors ≈ 236 s (69 iterations),
warm refit ≈ 18 s (1 iteration). Periodic refits are warm, so they meet the 60 s target; a cold refit at that
scale does not. With the E1 default of 8 nodes ([E1 §7](spikes/E1-simulated-students.md)) refits take about half
as long (10⁶: cold 12.8 s, warm 1.2 s; 10⁷: cold ≈ 126 s, warm 9.6 s); still open: float32 kernels, a coarse-to-fine
refit, or a probability-space product for binary outcomes.

## 9. Later [LATER]

- **Multi-dimensional ability** (MIRT): `θ_v ∈ R^d` with unit loadings by skill group (family, op class, "missing
  behavior", repo domain). v1 reserves optional per-group ability offsets `θ_v + θ_{v,g}` with shrinkage (`difficulty.skill_groups`), off by
  default and not implemented yet (a non-empty list is rejected).
- 2PL discrimination parameters `a_u`.
- Hyperparameter learning (type-II ML / full Bayesian with NumPyro).
- Learning-progress estimates (expected change in θ from training on a task), feeding the teacher directly.
- Cross-workspace priors shipped with the package (pretrained feature weights).
