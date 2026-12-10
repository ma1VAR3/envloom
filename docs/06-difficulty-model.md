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
The integral is computed with Gauss–Hermite quadrature (16 nodes [DEFAULT]). Regressions:
`logit P(no regression) = γ_0 + γ_v·θ_v − γ_n·g(n_s) + γ_d·decoys` (small logistic sub-model).
For rule `fraction`: expected reward = mean of marginals; full distribution = mixture over η of Poisson-binomials.
For `opaque`: single unit with `b_task`.

### 2.3 Priors
```
θ_{v0}        ~ N(μ_0, s_0²)                      # μ_0 from offline calibration of that model, else population prior
θ_{v_{i+1}}   ~ N(θ_{v_i} + δ·Δ_i, τ²·Δ_i)        # random walk over training steps Δ_i between versions; δ ≥ 0 optional drift
b_u           ~ N(w_f · x_u + ρ_{repo(u)}, σ_b²)  # x_u = unit features (05 §1.3); ρ = repo offset
ρ_repo        ~ N(0, σ_ρ²)
w_f, β_f, λ_f, γ ~ weak Gaussian priors
```
Defaults: `s_0 = 1.5, τ = 0.05 per 1k steps (tunable), σ_b = 1.0, σ_ρ = 0.7, σ_c = 0.3, σ_η = 1.0`. Hyperparameters
are fixed in v1 and checked by sensitivity analysis on simulated and real data; type-II ML estimation is [LATER].

Versions from **unrelated** models (offline profiles, e.g. Haiku vs Qwen) are separate chains with the population
prior; versions within one training run form a random-walk chain. A user MAY declare `parent_version` links
(e.g. resume from a checkpoint).

### 2.4 Observations used
- Per-unit outcomes from `units.json` (`solved/unsolved`; `error` dropped).
- Regression counts.
- Binary/fraction rewards are deterministic functions of the above for our families, so they add no extra
  likelihood; for opaque tasks the reward is the observation.
- Rollouts with `infra_error` are **excluded** ([D-18](00-vision-and-decisions.md#d-18)).
- Eval-only probes (`is_eval_only`) are used like any other observation (they are the cleanest data).

## 3. Inference

**Online update** (every `report` batch, milliseconds):
1. Newton/Laplace update of the current `θ_v` given fixed `b`, `c`, and the batch (1-D).
2. Assumed-density-filtering update of each touched `b_u` and `c_t` (diagonal Gaussian), integrating `η_r` by quadrature.

**Periodic refit** (every `difficulty.refit_every` reports [DEFAULT 2,000 unit-observations] and on `advance`):
MAP over all parameters with L-BFGS on the sparse objective; diagonal (or block-diagonal for θ chain) Laplace
covariance for uncertainty. Warm-started from the previous solution. Runs in a background thread; the online
state is swapped atomically. All refits are logged (`model_updated`) with metrics.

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

## 8. Later [LATER]

- **Multi-dimensional ability** (MIRT): `θ_v ∈ R^d` with unit loadings by skill group (family, op class, "missing
  behavior", repo domain). v1 includes optional per-group ability offsets `θ_v + θ_{v,g}` with shrinkage, off by default.
- 2PL discrimination parameters `a_u`.
- Hyperparameter learning (type-II ML / full Bayesian with NumPyro).
- Learning-progress estimates (expected change in θ from training on a task), feeding the teacher directly.
- Cross-workspace priors shipped with the package (pretrained feature weights).
