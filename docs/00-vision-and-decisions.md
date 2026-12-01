# 00 — Vision, users, goals, and decision log

## 1. The problem

Post-training coding agents with RL needs large numbers of **executable environments**: a repository in a
container, an instruction, and a verifier that returns a reward. Today these are produced in three ways:

1. **Mined from history** (issues/PRs/commits): SWE-bench-style pipelines, SWE-rebench, SWE-Factory, R2E-Gym.
   Plenty of data, but difficulty is uncontrolled, many tasks are under-specified, and each task is fixed.
2. **Synthesized** (planted bugs, LLM-written environments): SWE-smith, BugPilot, SWE-Hub, Self-play SWE-RL,
   Envs-FORGE, SPADE. Scalable, but realism and validity are recurring concerns, and most tools still emit a
   **static** dataset.
3. **Hand-built by data vendors** for labs. High quality, very expensive; most of the cost is validity checking
   and difficulty tuning — work that can largely be automated.

Separately, RL training only learns from tasks the current policy **sometimes** solves. With group-relative
methods (GRPO family) a group of G rollouts that all pass or all fail has zero advantage and produces no
gradient. Research (online difficulty filtering, DAPO dynamic sampling, GRESO, MoPPS, SEC, Actor-Curator)
selects prompts online from a **fixed pool**; environment-design research (PLR, ACCEL, Envs-FORGE, SPADE)
creates tasks at the frontier but mostly in synthetic or LLM-generated settings.

**Gap:** no tool creates environments **from real repositories, with deterministic verifiers, across several
task families, on demand, at the current policy's frontier, with coverage control and reproducibility.** That
is what `envloom` does.

## 2. Users

| User | What they want from `envloom` | Constraints we must respect |
|---|---|---|
| **Frontier / post-training labs** | A task source that plugs into their RL loop and keeps tasks at the frontier; validated environments; difficulty metadata | They run everything on their own infra; will not send checkpoints or code out; have their own sandboxes and trainers |
| **Data vendors** | A production tool to build environment packets for clients; provenance, licensing, human review, reports | Clients may not share checkpoints, so vendors need offline calibration against reference models plus a sampler the client can run |
| **Researchers** | Reproducible experiments on curricula and environment design | Determinism, event logs, simulators |

## 3. Goals (v1)

- G1. Onboard 0 to hundreds of Python repos (public, private, local, or from a curated list) into reusable asset
  pools, with a feasibility report and accept/reject step ([03](03-repo-onboarding.md), [17](17-extensibility-and-embedding.md)).
- G2. Three task families end to end on a **family-agnostic core** ([04](04-family-interface.md)): **bug
  find-and-fix** with doc-grounded hidden-only bugs ([05](05-bugfix-family.md)), **test writing** scored by
  held-out mutation kill rate ([18](18-testwrite-family.md)), and **function reconstruction**
  ([19](19-reconstruct-family.md)). The family mix follows the user's goal and each repo's eligibility.
- G3. On-demand variant creation and online selection during training (teacher + difficulty model), learning from the trainer's rollouts.
- G4. Easy integration: a ~10-line change in the user's training script for supported trainers; Harbor tasks as the interchange format.
- G5. Offline mode: calibrate against reference models and export immutable packets (for evals and data vendors).
- G6. Reproducibility: same seed + same event log + same LLM cache ⇒ identical decisions and identical task bytes.
- G7. Quality: deterministic validation gates, anti-reward-hacking measures, reports, data card, human-review hook, cost dry-run.
- G8. Embeddable: pluggable storage (local, S3-compatible), catalog (SQLite, PostgreSQL), sandbox backend, job
  executor, event sinks and inference providers, with no vendor-specific code and no global mutable state, so
  services can be built on top of envloom ([17](17-extensibility-and-embedding.md)).
- G9. Batch generation: "N calibrated environments for model M now" as a single call, without a training session.

## 4. Non-goals (v1)

- Training models or shipping an RL trainer.
- Languages other than Python (target repos). [LATER]
- A UI. [LATER] — the API and reports must be rich enough for a UI to be added later.
- A learned (neural/RL-trained) teacher policy. [LATER] — v1 uses a Bayesian bandit; logs are designed so a learned teacher can be trained later.
- Hosted service. The tool runs entirely on the user's infrastructure.
- Multi-tenant orchestration (many users/sessions, quotas, scheduling), UIs and billing. Services built on
  envloom provide these; envloom provides the interfaces they need ([17 §1](17-extensibility-and-embedding.md)).

## 5. Decision log

Each entry: decision, reasoning, consequences. Cite by ID elsewhere.

<a id="d-01"></a>
### D-01 Open source, Apache-2.0; name `envloom` [DECIDED]
- **Decision:** Release as open source under Apache-2.0 under the name **`envloom`** (chosen 2026-11-13).
  Package, CLI and import name: `envloom`. Name checks on 2026-11-13: PyPI `envloom` free; the GitHub
  organization `envloom` already exists (created Feb 2026, one empty-description Rust repo, 0 stars), so the repo
  must live under another owner (e.g. the author's account or an org like `envloom-ai`); domains and trademarks
  not yet checked ([Q-01](15-open-questions-and-risks.md)).
- **Why:** Adoption by labs and vendors requires a permissive license; Apache-2.0 includes a patent grant and
  keeps a commercial path open.
- **Consequences:** All dependencies must be license-compatible. Generated tasks embed code from target repos,
  so their licenses must be tracked and shipped with exports ([03](03-repo-onboarding.md), [11](11-quality-and-reports.md)).

<a id="d-02"></a>
### D-02 Python only (target repositories) [DECIDED]
- **Decision:** v1 supports Python repositories only. The tool itself is written in Python.
- **Why:** Prior work (see [16](16-prior-work-and-archive.md)) was Python; the mutation, naturalization and
  verifier tooling exists for Python; scope must stay small until the pilot shows training gains.
- **Consequences:** Language-specific pieces (AST mutation, function index, test runner adapter, coverage) live
  behind interfaces so other languages can be added later.

<a id="d-03"></a>
### D-03 Harbor is the task interchange format; we ship no trainer [DECIDED]
- **Decision:** Every materialized task is a valid Harbor task directory (`instruction.md`, `task.toml`,
  `environment/Dockerfile`, `tests/test.sh` writing `/logs/verifier/reward.txt`, `solution/solve.sh`).
  We add a machine-readable per-unit results file (see [04](04-family-interface.md#verifier-contract)).
- **Why:** Harbor already has RL integrations (SkyRL `HarborGenerator`, Prime Intellect verifiers
  `HarborTaskset`/prime-rl recipe, Tinker cookbook, TRL Harbor integration). Emitting Harbor means our tasks
  run in those trainers with no conversion.
- **Consequences:** **Harbor 0.27.0 is pinned** (spike [S1](spikes/S1-harbor.md), 2026-11-30). Separate
  verifiers, `artifacts`, `no-network`/`allowlist` on docker, and the `oracle`/`nop`/`mini-swe-agent`/
  `claude-code` agents are all supported. (The prior project's 0.15.0 rejected allowlists on docker.) Tasks write
  both `reward.txt` and a `reward.json` of named values, so trainers that log named rewards surface per-unit
  outcomes without adapters ([S2](spikes/S2-trainer-integrations.md)).

<a id="d-04"></a>
### D-04 Online-first: training rollouts are the calibration signal [DECIDED]
- **Decision:** The primary mode is an **online session** attached to a training run: the tool proposes tasks,
  the trainer runs rollouts on its own infrastructure, and reports results back. Offline calibration and
  static packets are a secondary mode (export).
- **Why:** Calibrating every task against the initial checkpoint before training wastes compute: the policy
  changes, so those measurements go stale, and in GRPO the rollouts on a task *are* the training data. The
  model-independent work (onboarding, building units, materializing and validating variants) is cheap CPU
  work; rollouts are the only expensive, model-dependent step, and the trainer pays for them anyway.
- **Consequences:** The tool needs no inference budget in online mode. Every report carries a
  `policy_version`. Offline mode still exists for evaluation sets (must be static), data vendors whose
  clients won't share checkpoints, and SFT trajectory harvesting.

<a id="d-05"></a>
### D-05 Standalone package; the sampler also accepts any Harbor task [DECIDED]
- **Decision:** `envloom` is its own package and CLI, connected to other tools only through formats (Harbor,
  HF datasets) and adapters. The difficulty model and teacher accept **imported** Harbor tasks (e.g. from
  Repo2RLEnv or SWE-smith converted to Harbor), treating each as a single opaque unit.
- **Why:** The sampler/curation layer is useful to people who do not use our generators, which drives adoption
  and turns other generators' output into our input. Contributing into another project (e.g. as a Repo2RLEnv
  pipeline) would tie us to its abstractions (it removed synthetic-bug generation as "unrealistic") and give
  up a product identity.
- **Consequences:** Imported tasks get measurement, filtering, validation gates and the per-task Beta fallback
  model ([06](06-difficulty-model.md#fallback)); they cannot be moved along knobs. A generic hint knob is
  [LATER].

<a id="d-06"></a>
### D-06 Family-agnostic core built on units, compositions and knobs [DECIDED] (v1 scope updated by D-35)
- **Decision:** Every task family is a plugin that declares a **unit type**, a **variant space** (unit subsets ×
  knobs), a **materializer**, a **verifier with per-unit results**, and a **composition rule**. All adaptive
  machinery works on these abstractions. v1 ships the bug-fix family plus a **test-only** detection family to
  keep the core honest.
- **Why:** The owner's goal is any SWE task type. Units/compositions cover bug fixing (unit = bug), detection
  (unit = bug), test writing (unit = held-out mutant), docs audit (unit = planted doc error), PR review
  (unit = regression hunk), reconstruction (unit = removed function). "Single hard bug" and "confounders" are
  knobs, not families.
- **Consequences:** The core may not import anything family-specific. See [04](04-family-interface.md).

<a id="d-07"></a>
### D-07 Difficulty model: unit-level IRT with one ability per policy version; per-task Beta fallback [DECIDED]
- **Decision:** Model the probability that policy version *v* solves unit *u* as a logistic function of
  `θ_v − b_u` (plus knob effects), compose unit probabilities into a task pass probability with a learned
  correction, place a random-walk prior on θ across versions, and hierarchical priors on `b_u` from unit
  features and repo offsets. Use per-task discounted Beta posteriors (MoPPS-style) for opaque tasks or when
  the IRT model is miscalibrated.
- **Why:** (a) predicts pass rates for variants never built or run — this is what makes on-demand creation
  cheap; (b) observations stay useful after the policy changes, because they inform task difficulty, not just
  current skill (handles staleness); (c) one rollout updates predictions for every task via θ; (d) per-unit
  outcomes are observed even in failed rollouts, so each rollout yields many data points.
- **Consequences:** Verifiers MUST emit per-unit results. See [06](06-difficulty-model.md).

<a id="d-08"></a>
### D-08 Teacher: Bayesian structured bandit in v1; learned teacher later [DECIDED]
- **Decision:** Task selection and creation is formulated as a (PO)MDP but solved in v1 with Thompson sampling
  over the difficulty model plus explicit scoring (learning value × novelty − staleness/cost) and constraints.
- **Why:** One training run gives the teacher only thousands of noisy, delayed decisions — too few to train a
  neural teacher. A Bayesian bandit is sample-efficient and interpretable. Logs are designed so a teacher
  policy can later be learned across many runs (offline RL / meta-learning).
- **Consequences:** Event logs MUST record every candidate set, score and decision. See [07](07-teacher-sampler.md).

<a id="d-09"></a>
### D-09 Exploration vs exploitation across repos: hierarchical priors + novelty tiers + overfitting detector + hard caps [DECIDED]
- **Decision:** Neither "cover all repos first" nor pure exploitation. (1) Pool difficulty across repos so a new
  repo's first variant is already predicted near the target band (exploration is cheap). (2) Score novelty in
  three tiers: repeat task < new unit subset in a seen repo < new repo, decaying with exposure. (3) Hold out
  some repos and monitor the gap between training-repo and held-out progress; widen exploration
  automatically when the gap grows. (4) Hard caps on per-task reuse and per-repo share of recent batches.
- **Why:** Prevents overfitting to a few repos (the owner's concern) without wasting rollouts on badly sized
  tasks from unexplored repos.
- **Consequences:** Trainers must support occasional evaluation-only rollouts for held-out probes, or the
  user supplies held-out eval results. See [07](07-teacher-sampler.md#overfitting-detector).

<a id="d-10"></a>
### D-10 Reproducibility via derived seeds, content addressing, LLM record/replay and event-log replay [DECIDED]
- **Decision:** All randomness derives from a global seed via `H(global_seed, stage, scope_ids…)`. All LLM calls
  go through a content-addressed record/replay cache. Tasks are content-addressed. Teacher decisions are a
  pure function of (config, seed, event log prefix).
- **Why:** The owner wants results others can verify. Agent rollouts and training are not deterministic, but
  every artifact and decision the tool makes can be.
- **Consequences:** See [09](09-reproducibility-and-caching.md).

<a id="d-11"></a>
### D-11 LLM usage in tiers, toggled per family and per role; no LLM in rewards by default [DECIDED]
- **Decision:** Tier 0 no LLM; Tier 1 LLM at build time only, always checked by deterministic gates
  (grounding audit, naturalization, ticket wording, environment setup help); Tier 2 LLM-authored units passing
  the same gates; Tier 3 LLM judge in the reward, off by default and only for what cannot be grounded.
- **Why:** Owner wants to avoid LLM judges wherever grounding is possible, while offering LLM-heavy options.
- **Consequences:** See [10](10-llm-usage-tiers.md).

<a id="d-12"></a>
### D-12 Many repos per command; one repo is the unit of caching and reporting [DECIDED]
- **Decision:** Commands take lists of repos and process them in parallel. Internally each repo has its own
  profile, assets, cache and report.
- **Why:** Repos are independent, so parallelism is free; per-repo isolation keeps caching and failure handling simple.

<a id="d-13"></a>
### D-13 Workspace + catalog + export specs with lockfiles (no folder-as-bundle, no mutable keep flags) [DECIDED]
- **Decision:** A workspace holds every repo, unit, task, session and export, indexed in a SQLite catalog.
  Exports are defined by a declarative spec (filters, quotas, splits, seed) and produce a lockfile of task IDs
  + content hashes and an immutable packet.
- **Why:** A task can belong to several bundles (train, eval, per-target); folders cannot express that.
  Mutable keep flags silently change what the next bundle contains.

<a id="d-14"></a>
### D-14 Calibration targets for development [DECIDED, details (verify)]
- **Decision:** Development calibration uses paid cheap APIs; **no local models**, no free tiers for real
  measurements (free tiers allow far fewer tokens/requests per day than one long agent rollout needs; local
  Macs process long prompts too slowly). Profiles:
  - **Calibration proxy (main, updated 2026-11-30):** **Qwen3.8-27B** (dense, Apache-2.0) via **OpenRouter** in
    the **mini-swe-agent** harness. OpenRouter lists it at $0.06 / $1.96 per M input/output tokens with a very
    large context (verify the served limit). Agent rollouts are input-dominated, so this is the cheapest option
    (~$0.14 per rollout) and avoids the context limit of Qwen3-14B ([S3](spikes/S3-models-and-pricing.md)).
  - **Small-student check:** Qwen3-14B via OpenRouter ($0.12 / $0.24, ~41K context). It is cheaper to fine-tune
    later (LoRA SFT on one GPU), so it stays in the plan for the GPU pilot and small calibration checks.
  - **Baseline model for later training comparisons:** Ai2 SERA-14B (Qwen3-14B fine-tuned for SWE agents,
    41.7% SWE-bench Verified per its card, Python-validated).
  - **Second profile:** Claude Haiku 5.5 (`claude-haiku-5-5`) in Claude Code — $0.10/$0.50 per M input/output
    tokens for prompts up to 100K, $0.50/$2.50 beyond (verify).
  - **Showcase only:** Claude Sonnet 5.5 (`claude-sonnet-5-5`) in Claude Code, sparingly.
- **Why:** Calibrate against the model that will be trained and in the harness it will be trained in.

<a id="d-15"></a>
### D-15 Development rollout budget: target < $50/month, hard max $100/month [DECIDED]
- **Consequences:** The cost dry-run ([11](11-quality-and-reports.md#cost-dry-run)) and per-session budgets are
  mandatory features; experiments are designed to fit ([13](13-evaluation-plan.md)).

<a id="d-16"></a>
### D-16 Validate the adaptive machinery without GPUs using a "stand-in checkpoint ladder" [DECIDED]
- **Decision:** Before any training, emulate an improving policy with a sequence of API models of increasing
  strength as successive `policy_version`s, plus fully synthetic simulated students. GPU training pilot comes later.

<a id="d-17"></a>
### D-17 Validity rule for hidden-only units: must contradict a verbatim documentation passage [DECIDED]
- **Decision:** A unit that the shipped (visible) tests cannot detect is allowed only if it contradicts a
  verbatim quote (≤ 300 characters) from the repo's documentation, verified by exact string match plus an LLM
  audit (two judges must agree, Tier 1). With LLM disabled, hidden-only units are disallowed (or allowed only
  with an explicit `allow_ungrounded_hidden` flag that marks them in reports).
- **Why:** In the prior project, an audit found 9 of 24 hidden-only bugs in a first version were not
  derivable from the docs — unfair tasks. Grounding makes "the docs are the spec" a checkable promise.

<a id="d-18"></a>
### D-18 Rewards: per-unit results always; configurable reward modes; infrastructure failures are never scored as 0 [DECIDED]
- **Decision:** Verifiers emit per-unit outcomes, regressions, and an `infra_error` flag. Reward modes: binary
  (all units + no regressions), fraction, vector. Rollouts with `infra_error` are excluded from the difficulty
  model and flagged to the trainer for masking.
- **Why:** Dense signal for RL and for the difficulty model; in the prior project verifier timeouts under load
  were silently scored as failures, which corrupts both training signal and calibration.

<a id="d-19"></a>
### D-19 Library-first integration; adapters for major trainers; HTTP optional [DECIDED]
- **Decision:** A Python `TaskSource` (iterable of task handles) + `report()` callback is the core API, with
  adapters for SkyRL, verifiers/prime-rl, OpenEnv, TRL, and an optional HTTP service. Reports carry
  `policy_version` to support asynchronous/off-policy trainers.
- **Why:** Labs will not call an external service per rollout; they will add a library to their loop.

<a id="d-20"></a>
### D-20 v1 repository set: 5 known + 5 new [DECIDED]
- **Known (re-built from scratch with the new pipeline):** pyparsing 3.3.3, Python-Markdown 3.11.2,
  python-dateutil 4.0.0, marshmallow 4.3.1, Jinja2 3.1.6.
- **New:** 5 diverse Python libraries chosen with the onboarding feasibility report ([03](03-repo-onboarding.md));
  selection is [OPEN] ([Q-07](15-open-questions-and-risks.md)).

<a id="d-21"></a>
### D-21 Quality extras are in scope for v1 [DECIDED]
Cost dry-run; difficulty predictor that improves with data; anti-hacking checks (tamper detection, wrong-solution
probes); data card (diversity, unit classes, family mix, pass-rate histograms); human-review sampling hook;
resumable, cached runs. See [11](11-quality-and-reports.md).

<a id="d-22"></a>
### D-22 Exported packets are immutable and content-hashed [DECIDED]
- **Why:** A curriculum's state references task IDs; tasks behind an ID must never change.

<a id="d-23"></a>
### D-23 Units are naturalized at asset-build time, not at materialization time [DEFAULT]
- **Decision:** Each unit's final code change (after naturalization and its equivalence check) is computed once
  when the asset pool is built. Materializing a variant only applies precomputed, non-overlapping patches and
  runs gates.
- **Why:** Keeps materialization fast (seconds to minutes, CPU only), deterministic and LLM-free, which the
  online prefetch buffer needs. One unit per function guarantees patches don't conflict.

<a id="d-24"></a>
### D-24 Repository renaming to a fork namespace [DEFAULT]
- **Decision:** Onboarded repos are renamed to a neutral namespace (e.g. `pyparsing` → `acme_parse`), with
  imports, tests and docs rewritten, and fresh git history.
- **Why:** Reduces direct recall of upstream code by the policy; hides upstream history that would reveal fixes.
  Memorization is reduced, not eliminated (see [15](15-open-questions-and-risks.md)).
- **Update (D-31):** default **on for public repos, off for private repos** (private code is unlikely to be in
  pretraining data, and renaming makes the model less useful on the real codebase).

<a id="d-25"></a>
### D-25 Pluggable storage: local filesystem by default, any S3-compatible object store supported [DECIDED]
- **Decision:** All workspace files and blobs go through a `Storage` interface built on `fsspec`. Defaults to the
  local filesystem. S3-compatible stores (configurable endpoint URL) are supported in-tree. Other backends plug in
  via `fsspec` protocols or entry points. Jobs work on a local, content-addressed working set synced to storage.
- **Why:** Embedders and teams need shared, durable storage; tying envloom to a local disk would force forks.
- **Consequences:** No module reads or writes workspace paths directly. Immutable content-addressed blobs; mutable
  state lives in the catalog. See [17 §2.1](17-extensibility-and-embedding.md).

<a id="d-26"></a>
### D-26 Pluggable catalog: SQLite by default, PostgreSQL supported [DECIDED]
- **Decision:** The catalog is implemented with SQLAlchemy Core behind a `Catalog` interface. SQLite (default) and
  PostgreSQL are supported in-tree. Other SQL dialects or custom implementations plug in. Versioned migrations.
- **Why:** SQLite is zero-ops for individuals; hundreds of repos and concurrent jobs need a server database.
- **Consequences:** No raw SQL outside the catalog package; no dialect-specific features without a fallback.

<a id="d-27"></a>
### D-27 Pluggable sandbox backend for envloom's own container work [DECIDED]
- **Decision:** Onboarding test runs, validation gates and offline calibration run containers through a
  `SandboxBackend` interface. The default is Harbor with local Docker, and Harbor's cloud providers work through
  config. Custom container platforms plug in.
- **Consequences:** The `Runner` ([08 §5](08-api-and-integrations.md#runner)) and onboarding use this interface.

<a id="d-28"></a>
### D-28 Long operations are jobs with handles [DECIDED]
- **Decision:** Onboarding, asset building, batch generation and calibration return a `JobHandle` (status,
  progress events, result, cancel, wait) executed by a pluggable `JobExecutor` (in-process pool by default).
- **Why:** These take minutes to hours; callers (scripts, services, agents) must be able to poll, stream and
  cancel. Idempotent, resumable jobs can be retried by external executors.

<a id="d-29"></a>
### D-29 Event sinks for observability [DECIDED]
- **Decision:** Every event (session records, job progress, gate results, model updates, costs) is published to
  pluggable `EventSink`s: the JSONL log (system of record for replay), Python callbacks, OpenTelemetry (optional
  extra). Delivery to non-log sinks is asynchronous and best-effort.
- **Why:** Users and services need tracking, dashboards and analysis on top of envloom without patching it.

<a id="d-30"></a>
### D-30 Inference through OpenAI-compatible endpoints and LiteLLM slugs; no vendor-specific code [DECIDED]
- **Decision:** Build-time LLM calls and calibration profiles accept any OpenAI-compatible base URL (hosted APIs,
  gateways, self-hosted vLLM) or LiteLLM model slug, plus the Anthropic API. The default provider is OpenRouter.
- **Why:** Users choose where inference runs; the tool must not assume one vendor.

<a id="d-31"></a>
### D-31 Repository sources, visibility and scale [DECIDED]
- **Decision:** A workspace holds 0 to hundreds of repos from public git, private git (credentials from env or the
  git credential helper, never stored), local paths, archives, or a **curated registry** of pre-vetted public repos
  shipped with envloom. Each repo records `visibility: public | private`, which changes defaults (renaming, license
  gating).
- **Consequences:** Onboarding and asset building are parallel jobs; the teacher samples repos instead of scanning
  all ([17 §3](17-extensibility-and-embedding.md)).

<a id="d-32"></a>
### D-32 Goals drive the family mix; repo eligibility constrains it [DECIDED]
- **Decision:** Users choose a goal (`bug_fixing`, `test_writing`, `codebase_specialization`, `general`). envloom
  maps it to family weights and applies per-repo eligibility from the onboarding profile (e.g. hidden-only bugfix
  units need prose docs). Explicit `teacher.families_mix` overrides.
- **Why:** Private repos often lack docs; "a model that knows our codebase" is a legitimate goal of its own.

<a id="d-33"></a>
### D-33 With few repos, hold out by module or unit subset instead of by repo [DECIDED]
- **Decision:** When fewer than `teacher.holdout.min_repos_for_repo_holdout` (default 5) repos are active, the
  overfitting detector ([07 §5](07-teacher-sampler.md#overfitting-detector)) holds out modules (or, failing that, a
  unit subset) within repos. Novelty tiers then count new modules and new units instead of new repos.

<a id="d-34"></a>
### D-34 Usage modes: batch generation, online session, export; orchestration is out of scope [DECIDED]
- **Decision:** envloom supports batch generation (`ws.generate`), online sessions, and export/import
  ([17 §1](17-extensibility-and-embedding.md)). Multi-tenant orchestration is out of scope; in exchange envloom
  has no global mutable state, so many workspaces and sessions can run side by side.

<a id="d-35"></a>
### D-35 v0.1 ships three families: bugfix, testwrite, reconstruct [DECIDED]
- **Decision:** In addition to `bugfix`, v0.1 ships `testwrite` (mutation kill rate, [18](18-testwrite-family.md))
  and `reconstruct` (re-implement removed functions, [19](19-reconstruct-family.md)). `detect` stays test-only.
- **Why:** Both work without prose docs (private repos) and reuse onboarding and mutation infrastructure.
  `reconstruct` serves codebase specialization, and three families exercise the family-agnostic core properly.
