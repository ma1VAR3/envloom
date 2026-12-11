# 07 — Teacher / sampler

The teacher decides, on every `propose(n)` call, **which tasks the trainer should run next** — reusing an
existing task, creating a new variant of a repo already in play, or opening a repo not yet used — and makes sure
the chosen tasks are materialized in time. Decisions: [D-08](00-vision-and-decisions.md#d-08),
[D-09](00-vision-and-decisions.md#d-09).

## 1. Formulation

Formally a POMDP:
- **State:** posterior over the student's abilities and unit/task difficulties ([06](06-difficulty-model.md)),
  exposure/coverage statistics, materialized-task archive, prefetch buffer contents.
- **Action:** a batch of variant specs (each: reuse task *j* | new variant of repo *r* | variant of unseen repo *r′*).
- **Reward:** the student's learning progress (unobserved directly; proxied, §3).
- **Transition:** the student's training (unknown, non-stationary).

v1 solves it approximately as a **Bayesian structured bandit**: Thompson sampling over the difficulty model,
explicit scoring, and constrained batch selection. Rationale: a single training run provides only thousands of
noisy, delayed decisions — far too few to train a neural teacher; a model-based bandit is sample-efficient and
interpretable. Related work: Teacher–Student Curriculum Learning, PAIRED/ACCEL/PLR (environment design), SEC and
Actor-Curator (bandits for LLM RL), MoPPS, GRESO, online difficulty filtering, Envs-FORGE, SPADE
([16](16-prior-work-and-archive.md)). A learned teacher trained across many runs' event logs is [LATER] (§10).

## 2. Inputs (config `teacher.*`, see [12](12-config-reference.md))

`band` (default `[0.25, 0.75]`), `group_size` G (default 8), `objective` (`mixed_group` | `variance` |
`custom`), `batch_diversity` weights, `novelty` weights, caps, holdout settings, `families` mix, `max_units`,
`knob_ranges`, `prefetch` sizes, `explore_floor`, presets ([12](12-config-reference.md#presets)), and the user's
**goal**, which sets default family weights. Each repo's `eligible_families` constrains them
([D-32](00-vision-and-decisions.md#d-32), [17 §4](17-extensibility-and-embedding.md)).

**Batch generation** ([17 §1](17-extensibility-and-embedding.md)) reuses this teacher against a fixed offline
profile: it proposes, the runner rolls out, the model updates, and it stops when `n` tasks are confidently inside
the band or the budget is spent.

## 3. Scoring a candidate

For each candidate spec `s`, with one shared posterior sample (Thompson):

```
p̃_s        = predicted pass probability (06 §2.2) under the sample
L(s)       = learning value:
               mixed_group: 1 − p̃^G − (1 − p̃)^G      # P(a group of G has nonzero advantage)  [DEFAULT]
               variance:    p̃ (1 − p̃)                 # learnability (Foster & Foerster)
             × band_weight(p_mean_s)                  # soft window: 1 inside band, decays outside
N(s)       = novelty multiplier (§4)
I(s)       = information bonus: κ · Var[p_s] · 1{p_mean_s within widened band}   # value of measuring uncertain, near-frontier tasks
C(s)       = cost penalty: expected rollout cost (from n, repo, history) + materialization wait if not ready
score(s)   = L(s) · N(s) + I(s) − μ · C(s)
```
For `fraction` reward modes, `L` uses the predicted reward variance instead of the binary formula.

Offline presets change the objective, e.g. `frontier_eval` scores tasks whose upper credible bound on pass@k is
below a threshold **and** that pass all validity gates (hard-but-valid), and `sft_harvest` targets tasks a strong
profile solves with probability in `[0.3, 0.9]` (useful trajectories).

## 4. Novelty and coverage <a id="novelty"></a>

Three tiers, each with count-based decay (`1/sqrt(1 + exposures)`):

| Tier | Candidate type | Base weight [DEFAULT] |
|---|---|---|
| T0 | Re-use an existing task | 1.0 × reuse decay (and 0 after `max_task_reuse`, default 4 groups) |
| T1 | New unit subset / knob setting in a repo already in play | 1.3 |
| T2 | Variant of a repo not yet used in this session | 1.6 |

Unit-level novelty also counts: a candidate whose units were all seen many times gets lower weight than one
with fresh units (`unit_novelty = mean_u 1/sqrt(1 + seen_u)`).

**Hard caps:** a repo's share of the last `W` proposals ≤ `max_repo_share` [DEFAULT 0.25 when ≥ 5 repos active];
per-task reuse ≤ `max_task_reuse`; a family's share follows `families.mix` within tolerance; at least
`explore_floor` [DEFAULT 10%] of each batch goes to T1/T2 candidates.

## 5. Overfitting detector <a id="overfitting-detector"></a>

- **Held-out repos** ([03 §4](03-repo-onboarding.md#4-holdout-marking)) are never proposed for training. With fewer
  than `holdout.min_repos_for_repo_holdout` (default 5) active repos, hold out **modules** within repos (or, if a
  repo has too few modules, a fixed unit subset) instead ([D-33](00-vision-and-decisions.md#d-33)). Novelty tiers
  then count new modules and new units rather than new repos.
- Every `holdout.every_steps` [DEFAULT 200 trainer steps] (or on `advance`), the teacher selects a small set of
  **eval-only** probes on held-out-repo variants predicted near the band (event `holdout_probe_requested`).
  **Default delivery [DEFAULT, from spike S2]:** none of the major trainers exposes a no-gradient rollout flag, so
  the session exposes them via `holdout_tasks()`. The user runs them in their periodic evaluation loop and reports
  them with `is_eval_only=True`. In-loop probes are an adapter feature only where a trainer supports them.
- Estimate two abilities: `θ_train` (from training-repo observations) and `θ_holdout` (from probes), both on the same
  scale because unit difficulties for held-out repos come from the shared feature prior.
- If `θ_train − θ_holdout` grows faster than `gap_tolerance` per 1k steps, multiply T2 and unit-novelty weights by
  `1 + η_explore` (bounded) and log `exploration_adjusted`; decay back when the gap closes. This converts the
  overfitting worry into a measured control loop.

## 6. Candidate generation

Each `propose(n)` builds a candidate set of size ~`candidates_per_slot × n` [DEFAULT 20×]:
1. **Archive:** materialized, valid tasks for non-holdout repos, filtered by caps.
2. **Prefetch buffer:** ready, validated new variants (§7).
3. **Subset search** <a id="subset-search"></a> (unbuilt specs): for a sampled repo/family, find unit sets and
   knobs whose predicted pass rate is near the band center:
   - start from a seed unit sampled by unit novelty; greedily add units (respecting exclusivity, hidden-fraction
     and other constraints) choosing the unit that moves `p̃` toward the target while maximizing diversity (op class,
     module); stop when `p̃` enters the band; optionally run a small beam (width 4).
   - alternatively adjust knobs (hint level, stated count) along declared directions when unit moves overshoot.
   - this is the deterministic, model-guided analogue of ACCEL's "edit a level toward the frontier" and
     Envs-FORGE's per-seed synthesis action — but over validated units, so no LLM is needed at proposal time.
4. **Unseen repos:** for each eligible repo not yet used, one subset-search candidate (T2).

## 7. Prefetch buffer <a id="prefetch"></a>

Materializing a new variant takes seconds to minutes (container build, oracle/nop and per-unit gates). The trainer
must not wait. The teacher maintains, per active repo × family, a buffer of `prefetch.per_repo` [DEFAULT 4]
**validated** variants targeted at the predicted frontier `prefetch.lookahead_steps` ahead (extrapolating θ with
the drift term). Background workers fill it. If a selected unbuilt spec is not ready within `prefetch.max_wait_s`
[DEFAULT 0 for training proposals], the teacher substitutes the best ready candidate and keeps building the original
for later. Specs that fail gates are logged (`materialize_failed`) and their units' compatibility notes updated.
[DEFAULT, Phase 3] The session does the substitution, from logged state only (the teacher's scored candidates
that are built, by score, then the ready buffer, then the archive), and fills the buffer from
`Teacher.prefetch_targets` through the job executor; see [08 §1.1](08-api-and-integrations.md) and
[09 §6.1](09-reproducibility-and-caching.md#resumability).

## 8. Batch selection

Greedy selection maximizing `Σ score(s)` minus a diversity penalty (pairwise: same repo, same family, overlapping
units, same module) — a submodular objective, so greedy is near-optimal — subject to caps. Ties broken by the
derived RNG ([09](09-reproducibility-and-caching.md)). The event `proposal` records the top-K scored candidates, a
random sample of the rest, the posterior sample seed, and the selected specs, so decisions are replayable and usable
for learning a teacher later.

## 9. Cold start

No observations yet: θ prior from the target profile (if an offline calibration exists for that model) or the
population prior; unit priors from the workspace-global feature model ([06 §5](06-difficulty-model.md)). The first
batches are exploration-heavy (higher `explore_floor`, wider band) and spread across repos; the band narrows
automatically as θ's posterior variance shrinks. Optional warm start: `envloom calibrate --anchors` runs a few
rollouts with a cheap reference profile on anchor variants per repo (tens of rollouts, not thousands).

## 10. Later [LATER]

- **Learned teacher:** train a policy (offline RL / meta-learning) on many sessions' event logs to predict learning
  progress and choose actions; the v1 bandit is both baseline and data collector.
- Better learning-progress signals: absolute advantage (SEC), parameter-change (PACE), measured held-out deltas.
- Multi-objective curricula across families with skill-level targets.
- Teacher-side LLM generation of brand-new unit types on demand (SPADE-style designer) gated by the same validators.
- Generic hint ladders for imported tasks.
