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
([16](16-prior-work-and-archive.md)). A learned teacher trained across many runs' event logs is [LATER] (§11).

## 2. Inputs (config `teacher.*`, see [12](12-config-reference.md))

`band` (default `[0.25, 0.75]`), `group_size` G (default 8), `objective` (`mixed_group` | `variance` |
`custom`), `batch_diversity` weights, `novelty` weights, caps, holdout settings, `families` mix, `max_units`,
`knob_ranges`, `prefetch` sizes, `explore_floor`, presets ([12](12-config-reference.md#presets)), and the user's
**goal**, which sets default family weights. Each repo's `eligible_families` constrains them
([D-32](00-vision-and-decisions.md#d-32), [17 §4](17-extensibility-and-embedding.md)).

**Batch generation** ([17 §1](17-extensibility-and-embedding.md)) reuses this teacher against a fixed offline
profile: it proposes, the runner rolls out, the model updates, and it stops when `n` tasks are confidently inside
the band or the budget is spent. [DEFAULT] "Confidently inside" means a built task whose 90% predicted interval
lies inside the band widened by `margin` (default 0.1) on each side; details in
[08 §1.2](08-api-and-integrations.md).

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

No observations yet: θ prior from the target profile (if an offline calibration exists for that model:
`ws.calibrated_ability(profile_id).prior()`, used as `advance(..., new_chain=True, prior_mean=, prior_sd=)`,
[08 §5.4](08-api-and-integrations.md#runner)) or the population prior; unit priors from the workspace-global feature model ([06 §5](06-difficulty-model.md)). The first
batches are exploration-heavy (higher `explore_floor`, wider band) and spread across repos; the band narrows
automatically as θ's posterior variance shrinks. Optional warm start: `envloom calibrate --anchors` runs a few
rollouts with a cheap reference profile on anchor variants per repo (tens of rollouts, not thousands).

## 10. Implementation notes (v1, `envloom.teacher`) [DEFAULT] <a id="implementation"></a>

Choices made when implementing `BanditTeacher` (`envloom.teacher.bandit`); each may be refined with a recorded
reason.

**Contract.** The teacher is built over a `TeacherContext` (`envloom.teacher.base`) and never touches storage,
the catalog or sandboxes; sessions and batch generation build it with `envloom.teacher.make_teacher(context,
config, seed)`. Protocol hooks: `drain_adjustments()` returns the `exploration_adjusted` payloads for the session
to log, `diagnostics()` a JSON status (θ_train, θ_holdout, gap, gap rate, exploration multiplier, probe due),
`substituted(selected, delivered)` moves one exposure (reuse count, unit/repo/module novelty, the repo/family
window) from a selected spec to the ready task the session delivered in its place. Extra: `holdout_plan()` the
current split. `propose` draws one 63-bit
seed from the passed `rng`; the posterior draw, search, tie-breaks, probes and the scored-record sample use
generators derived from it, and `Proposal.rng_path` is `teacher/<seed hex>`. Exposure is counted when a task is
proposed (one group per selection) and corrected by `substituted`, so `observe` only feeds the overfitting
detector.

**Knob normalization.** Teacher specs always carry every knob of the family's knob schema with defaults filled
in (`knob_schema().model_validate(knobs).model_dump(mode="json")`, `None` values dropped). Archive and ready
tasks are matched to generated candidates by the variant ID of their normalized spec, so a task whose spec omits
defaults (e.g. from `Workspace.sample_specs`) is never proposed twice under two IDs; exposure counts use the
normalized ID. Filling rather than omitting defaults matters because the difficulty model encodes a missing knob
as 0, which differs from defaults such as `stated_count=True` ([04 §5](04-family-interface.md#5-knobs)).

**Candidates (§6).** Budget `candidates_per_slot × n`. Archive plus ready tasks of training repos come first
(only those whose units are all in the current training pool; reuse-capped); if they exceed half the budget, the
half closest to the band center under the posterior draw is kept. The rest of the budget seeds the subset search:
one seed per unseen repo (at most half the budget, chosen at random beyond that), then a multinomial over
repo × family with weight `mix_f(repo) / #repos` (mix renormalized per repo). Seed units are drawn with
probability ∝ `unit_novelty^m` (`m` = exploration multiplier; only visible units when the family requires
visible ones). Units of knob-driven kinds (`decoy`) are never searched over. The search
(`envloom.teacher.search`) moves a draft toward the band center under the posterior draw: too easy → add one of
6 random compatible units or step a knob harder; too hard → drop a unit or step a knob easier; inside the band →
stop; at most 8 steps; the step with the closest sampled probability wins (bonus 0.02 each for a new module or
unit kind) and the search stops when nothing gets closer. `beam_width` (constructor, default 1) keeps that many
drafts per seed. Knob steps: integers ±1 within the schema's `ge`/`le` (±3 around the default where a bound is
missing), booleans toggle, `Literal` strings move to the adjacent level; knobs with direction `unknown` and floats
are not moved. All seeds advance together, so each step is one batched model query.

**Scoring (§3).** `p̃` from one shared draw (`IrtPosteriorSample.pass_probabilities`), `p_mean` and the 90%
interval from `IrtModel.predict_many` (any `DifficultyModel` works through the per-spec fallbacks).
`variance` is scaled to `4 p̃ (1 − p̃)` so both objectives lie in [0, 1]; fraction reward modes use
`min(1, 4 · reward_var)`. Band weight: 1 inside, `exp(−(d/0.1)²)` at distance `d` outside. `Var[p]` comes from the
90% interval (normal approximation); the information bonus is `κ · Var[p] / 0.25` within the band widened by
0.15. Cost: 1 for a candidate that must be materialized first, plus 0.05 per extra unit (`cost_weight` defaults
to 0). Presets: `sft_harvest` uses the band [0.3, 0.9] with the variance objective; `frontier_eval` scores
`1 − p̃` for candidates whose upper 90% bound of pass@G is at most the band's upper end, without band weight.

**Novelty (§4).** `N = tier × unit_novelty^m`. Tier: reuse (proposed before in this session)
`reuse / sqrt(1 + exposures)`; unseen repo `new_repo · m`; in module mode a candidate touching an unexposed
module gets `new_repo · m` too (labelled `new_variant`); otherwise `new_variant`. The candidate kind is
recomputed from session exposure, so an archive task never proposed in this session is T1/T2, not T0.

**Selection (§8).** Greedy on `score − (1/√n) · Σ_selected penalty`, penalty = `same_repo` (same repo) +
`same_module` (shared module) + `unit_overlap` × Jaccard(units); the `1/√n` keeps penalties comparable across
batch sizes. Caps: per-repo count ≤ `max(⌊max_repo_share · N⌋, 1)` minus its count in the window tail, `N =
min(window, |window| + n)`, applied with ≥ 5 active training repos; per family `⌊(share + 0.1) · N⌋` (at least 1)
when the mix has several families; the explore floor `⌈explore_floor · n⌉` is met by restricting the last slots
to T1/T2 candidates. When no candidate satisfies the caps, the family cap, then the repo cap, then the floor are
relaxed for that slot rather than returning a short batch. Ties go to a random rank from the derived RNG.
`Proposal.scored` holds the top `2n` by score, the selected ones and `n` random others, sorted by score.

**Prefetch (§7).** `prefetch_targets(n)` fills up to `prefetch.per_repo` minus ready tasks per training repo ×
family, round-robin from a random start, two search seeds per wanted spec. The band is shifted to
`σ(logit(band) − Δθ)` with `Δθ` = slope of the recorded ability means (last 8 versions) × `lookahead_steps`/1000,
clipped to ±1.5 logits. Specs already archived, ready or exposed are skipped. Substituting a ready task for an
unbuilt selection when `max_wait_s` passes is the session's job.

**Cold start (§9).** `w = clip((sd_θ − 0.2)/0.8, 0, 1)` from the current version's ability sd; the band is
interpolated toward [0.1, 0.9] and the explore floor toward 0.5 by `w`. Without an `ability` method on the
model, `w = 0`.

**Holdout and detector (§5).** `envloom.teacher.holdout`. Repo mode when training plus holdout repos number at
least `min_repos_for_repo_holdout` and at least one repo is marked holdout; otherwise module mode on top of the
user's holdout repos: per training repo, a module (`Unit.locus.file`) is held out when a hash of
(seed, repo, module) is below 0.2 (at least the smallest-hash module); repos with fewer than 3 modules, and units
without a locus, hold out units by the same hash rule. Each decision depends only on that module or unit, so
adding units never moves others across the split. Probes are due at the first proposal and then whenever
`holdout.every_steps` trainer steps passed (checked on `advance`); they are placed in `Proposal.eval_probes`
when `include_eval_probes` is set: `holdout.probes` unit-disjoint variants of held-out units (search from
`4 × probes` seeds plus archived held-out tasks) closest to the band center by `p_mean`. The **session must not
pass eval-only results to `DifficultyModel.observe`**: the detector compares probe outcomes with predictions
that use only the feature prior for held-out units (a prequential alternative was tested and rejected, see
[06 §2.4](06-difficulty-model.md)). Per probe round (closed on `advance`, ≥ 8 unit outcomes),
a MAP fit of a logit offset `δ` (prior N(0, 1)) over unit outcomes against `predict_units` marginals (task
rewards against `reward_mean` for models without it) gives `θ_holdout = θ_train + δ`, gap `= −δ`. The gap
slope per 1k steps over the last 4 estimates drives the multiplier `m`: above `gap_tolerance_per_1k` it is
multiplied by `1 + explore_gain` (at most 3 times), at or below half the tolerance it decays by the same
factor to 1; each change yields an `exploration_adjusted` payload with weights `{new_repo, unit_novelty_exponent}`.

**Settings and state.** `update_settings` replaces the config and keeps exposure and detector state. `state_dict`
contains the config, exposure counters, the repo/family window, ability history, probe cadence and the detector,
and round-trips exactly through JSON.

**Simulation** (`envloom.sim.teaching.run_teacher_loop`, 2026-12-11, seeds 1–3, mean ± sd): 30 proposals × 16
groups × 8 rollouts per arm (3,840 rollouts), one new policy version per proposal 10 steps apart, student
`TrainingCurve(θ₀ = −1, gain 2, scale 150)`, `sim_difficulty_model` (default `difficulty:`), default `teacher:`.
Baselines: uniform random specs (1–5 units, default knobs) and the Phase 2 band stub (8 random candidates per
slot, one Thompson draw, keep those in the band). "Holdout gap" is the true θ of training repos minus held-out
repos at the end; "max repo share" the largest repo's share of all proposals.

| world: teacher | zero-variance groups | true p in band | true θ gain | holdout gap | max repo share | units used |
|---|---|---|---|---|---|---|
| 6 repos × 40, 1 holdout, transfer 0.5: uniform | 0.506 ± 0.083 | 0.221 ± 0.083 | 1.193 ± 0.125 | 0.130 ± 0.003 | 0.218 ± 0.012 | 200 |
| … band stub | 0.099 ± 0.013 | 0.730 ± 0.016 | 1.622 ± 0.009 | 0.115 ± 0.000 | 0.342 ± 0.038 | 176 |
| … **bandit** | **0.078 ± 0.010** | **0.778 ± 0.029** | **1.639 ± 0.006** | 0.117 ± 0.001 | **0.212 ± 0.004** | **200** |
| hard pool (b0 = 1): uniform | 0.714 ± 0.067 | 0.099 ± 0.026 | 0.817 ± 0.150 | 0.107 ± 0.014 | 0.218 ± 0.012 | 200 |
| … band stub | 0.146 ± 0.019 | 0.613 ± 0.037 | 1.588 ± 0.014 | 0.117 ± 0.002 | 0.366 ± 0.038 | 167 |
| … **bandit** | **0.125 ± 0.009** | **0.669 ± 0.024** | **1.607 ± 0.007** | 0.120 ± 0.001 | **0.210 ± 0.005** | **199** |
| 20 repos × 40, 4 holdout, transfer 0.3: uniform | 0.535 ± 0.052 | 0.199 ± 0.035 | 0.783 ± 0.069 | 0.080 ± 0.005 | 0.083 ± 0.006 | 575 |
| … band stub | 0.127 ± 0.008 | 0.668 ± 0.015 | 1.214 ± 0.007 | 0.098 ± 0.000 | 0.114 ± 0.010 | 402 |
| … **bandit** | **0.113 ± 0.017** | **0.713 ± 0.010** | **1.226 ± 0.014** | 0.100 ± 0.000 | **0.071 ± 0.000** | 509 |

The bandit keeps the stub's learning signal (slightly fewer zero-variance groups, slightly more ability gain)
while spreading proposals evenly over repos and units; the holdout gap is set by the student's transfer, not
by the teacher, in these worlds. Every arm covers all training repos. Proposal latency (n = 32, 640
candidates, laptop CPU): ≈ 40 ms (6 repos × 40 units), ≈ 77 ms (20 × 200), ≈ 120 ms (100 × 300). The slow test
`tests/sim/test_teaching.py` checks the first world.

## 11. Later [LATER]

- **Learned teacher:** train a policy (offline RL / meta-learning) on many sessions' event logs to predict learning
  progress and choose actions; the v1 bandit is both baseline and data collector.
- Better learning-progress signals: absolute advantage (SEC), parameter-change (PACE), measured held-out deltas.
- Multi-objective curricula across families with skill-level targets.
- Teacher-side LLM generation of brand-new unit types on demand (SPADE-style designer) gated by the same validators.
- Generic hint ladders for imported tasks.
