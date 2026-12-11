# 11 — Validation gates, anti-hacking, human review, reports, cost dry-run

Decision: [D-21](00-vision-and-decisions.md#d-21). All gates are deterministic; their results are stored per task
in the catalog and summarized in reports.

## 1. Common gates (every family, every materialized task) <a id="gates"></a>

| Gate | Check | Failure ⇒ |
|---|---|---|
| `build` | Agent and verifier images build from pinned digests | invalid |
| `nop` | Running the verifier on the unmodified task gives reward 0 (and family-specific: every unit unsolved) | invalid |
| `oracle` | Applying the reference solution gives reward 1 | invalid |
| `determinism` | nop and oracle verifier runs repeated `k=2` times give identical `units.json` | invalid |
| `leak_scan` | Instruction, agent environment and visible tree contain no unit ids, fix patches, verifier files, hidden tests, mutation markers, or provenance strings | invalid |
| `wrong_solutions` | Cheap wrong solutions fail: delete-the-body stubs, `pass`-everything, partial oracle (all but one unit fixed ⇒ that unit unsolved) | invalid |
| `resources` | Verifier completes within its timeout on the reference machine with margin ≥ 2× | flagged; invalid if > timeout |
| `license` | License notices present in task tree | invalid |
| family gates | e.g. bugfix per-unit observability ([05 §5](05-bugfix-family.md#5-family-specific-gates-at-materialization)) | invalid |

Phase 1 implementation [DEFAULT] (`envloom.gates`, `envloom.materialize.pipeline`): gates emulate
Harbor's flow through the `SandboxBackend` (base `/app` rebuilt from the clean fork, overlay applied,
`solution/solve.py`, `tests/verify.py`; [04 §3a](04-family-interface.md#task-layout)). `leak_scan`
reports a pattern only when it occurs more often than in the same file of the clean onboarded
repository (a library may legitimately contain marker words), never flags image references in build
metadata (`Dockerfile`, `overlay.json`), and also fails when a solution hunk's fixed text is already
present. `determinism` materializes the spec a second time (same task ID) and runs the nop verifier
twice (identical `units.json` without timings). `resources` uses the oracle run's duration.
`wrong_solutions` is implemented as bugfix's `partial_oracle`; delete-the-body stubs are not yet
checked. `GateResult.details_ref` carries a short explanation.

## 2. Anti-reward-hacking <a id="anti-hacking"></a>

Defenses designed in (the bugfix verifier implements all of them):
- **Separate verifier container, no network**; only the declared artifact directory is copied in.
- Strip `conftest.py`, `*.pth`, `sitecustomize.py`, `usercustomize.py`, compiled files; run Python isolated (`-I`),
  `--noconftest`, `-p no:cacheprovider`, per-test timeouts.
- **Pristine test copies**: agent edits to tests are ignored; edits to tests or test config are logged as a
  `tamper` signal in `units.json` (not penalized by default; configurable).
- **Tamper detection signals** surfaced to the trainer/report: modified test files, pytest config, packaging
  metadata, attempts to write outside the artifact dir, references to upstream package names, network attempts in
  the agent phase (if the backend reports them).
- **Upstream-copy detection**: diff the agent's artifact against the pristine upstream (renamed) version; an artifact
  that reverts large unrelated regions to upstream text is flagged (possible downloaded copy).
- No secrets or model API keys in the verifier environment.
- Held-out hidden tests are never shipped to the agent container (leak scan enforces).
Residual risk: agent code executes at import time in the verifier. Mitigated by isolation and resource limits; full
sandboxing of import-time code is [LATER].

## 3. Human review hook

- `review.sample_rate` [DEFAULT 0.02] of newly validated units and tasks (stratified by repo/op class) enter
  `ws/review/` as review items: diff, grounding quote, killing tests, instruction, gate results.
- `envloom review approve|reject <id> --note` records verdicts; rejected units become `blacklisted` and every task
  containing them is `retired`. Reviewer agreement and rejection rates appear in data cards.
- A Python callback `on_review_item(item)` lets vendors route items into their own tooling.

## 4. Cost dry-run <a id="cost-dry-run"></a>

`envloom cost --plan …` / `ws.estimate_cost(...)` before any spending:
- **assets/onboarding:** CPU-hours (from test runtimes × planned gate runs), build-time LLM tokens and $ (from role
  configs and per-call token estimates; refined from the cache's recorded usage once available).
- **calibrate:** rollouts × expected tokens per rollout (from history per repo/n bucket, else defaults) × profile
  pricing, with cache-read discounts where the provider offers prompt caching; shows a range and the budget check.
- **session:** expected materialization CPU and (for information) the trainer's rollout cost per proposed batch.
Commands with budgets refuse to start if the upper estimate exceeds the budget unless `--force`.

### 4.1 Cost dry-run v0 (Phase 1) [DEFAULT]

Implemented in `envloom.reports.cost` and `envloom.reports.pricing`; CLI `envloom cost estimate` (the v0 form of
`envloom cost --plan …`, which arrives with workspaces).
- **Prices:** a packaged, dated table `envloom/reports/pricing.yaml` with input/output $/Mtok per model (and
  long-prompt tiers), every row carrying `as_of` and `source` from [S3](spikes/S3-models-and-pricing.md) and marked
  **(verify)**. Keys are model IDs; `<provider>:<model>` rows apply to one provider only and take precedence.
  Overrides: a file of the same shape (`--pricing FILE`, merged per model) and, always winning, a target profile's
  own `pricing` when both input and output prices are set. Prices are never fetched live. Unknown prices give no
  number and a warning (never `$0`); totals then say they exclude those lines.
- **Tokens per rollout:** `envloom/reports/cost_defaults.yaml`, a range per rollout. *Low* = the largest usage
  measured in the S3 smoke test (14 steps, 60K input, 5.6K output; per-model rows for the three smoke-tested
  models). That task was trivially easy, so low is a floor. *High* = the S3 planning assumption (50 steps, 1.5M
  input, 25K output, no caching). The average prompt per step (input / steps) selects long-prompt price tiers.
  Cached-input fraction defaults to 0 (conservative) and is configurable. Replace both ends with measurements on
  realistic variants once Phase 1 calibration runs exist.
- **Build-time LLM:** per family and role (`build_llm` in the same file): share of candidate units needing the role
  × calls per unit (low/high) × tokens per call. Defaults for `bugfix`: two grounding judges (Haiku 5.5 and
  Qwen3.8-27B, half of candidates, 1–2 calls, 4K/0.5K tokens) and naturalization (Sonnet 5.5, every candidate, 1–2
  calls, 3K/1K tokens). `testwrite` and `reconstruct` use no build-time LLM by default. A role is skipped when
  `families.<f>.llm.<role>.enabled` is false; a string `families.<f>.llm.<role>.model` replaces the model.
  Assumption files deep-merge over the defaults (mappings merge, lists replace).
- **Estimators:** rollouts (calibration or batch generation: `n_tasks × rollouts_per_task × per-rollout cost`),
  build-time LLM (`n_units` candidates per family), and a total with one line per item. CPU-hours for
  onboarding/assets are not estimated yet; session materialization and rollout time are (4.2).
- **Budget checks:** `llm.budget_usd` applies to build-time LLM lines only; the user's budget (`--budget`)
  applies to the total. Each check reports `under` (high ≤ limit), `at_risk` (low ≤ limit < high) or `over`
  (low > limit). Anything but `under` counts as exceeded: `enforce_budget()` raises `BudgetExceededError`
  unless forced, and `envloom cost estimate` exits with status 1.
- `PricingRunnerCostEstimator` implements `Runner.estimate_cost_usd` from the same tables (built-in `oracle`/`nop`
  agents cost 0).

### 4.2 Planned operations, time and measurements (Phase 3, E-14) [DEFAULT]

`ws.estimate_cost(plan, ...)` / `envloom cost estimate --plan calibrate|generate|session|assets -w ws` build on
4.1 (`envloom.reports.estimate_plan`):
- **Plans.** `calibrate`/`generate`: materialize `n_tasks` tasks and run `rollouts_per_task` rollouts of the
  profile on each (defaults from the `calibration` config). `session`: materialize `n_tasks` proposed tasks and,
  with a profile, show the trainer's rollouts (`teacher.group_size` per task) for information. `assets`: the
  build-time LLM lines of 4.1.
- **Time.** Every line can carry sandbox time (`container_s_low/high`) and a parallelism; the estimate sums
  sandbox-hours and wall-clock hours (lines run one after another, each at its parallelism: rollouts at
  `runner.max_concurrency` bounded by `resources.max_parallel_containers`, materialization at
  `resources.max_parallel_cpu_jobs`). Rollout time without measurements: steps of the token range × 5–20 s per
  step + 60 s verifier, capped by the profile's timeout. Materialization: 30–600 s per task (oracle, nop,
  determinism and family gates each run the task's tests). Both are planning values in `cost_defaults.yaml`
  (`rollout_time`, `materialize_time`) until measured. Materialization costs no money in envloom (dollar
  columns 0).
- **Measurements.** With at least 5 measurements, the 25th–90th percentile of measured values replaces the
  assumptions: per-rollout cost and wall time of the profile's earlier rollouts (catalog, version
  `profile:<profile_id>`, infra errors excluded) and per-family materialization times recorded by calibration
  runs. Notes say `measured, n=…`.

## 5. Reports

All reports are Markdown + JSON (JSON is the source; Markdown is rendered from it), written under the relevant
`reports/` folder. A UI can be built on the JSON later.

**Reports v0 (Phase 1)** [DEFAULT]: pydantic models in `envloom.reports`, each with `schema_version` and a
`report_type`, built by functions that take schema objects or a `Catalog` and written to `Storage` as
`<prefix>.json` + `<prefix>.md` (`write_report`). Rendering is deterministic: sorted keys and rows, fixed number
formats, and no timestamp unless the caller passes `generated_at`. Implemented: onboarding (per repo) and the
multi-repo onboarding summary (`reports/onboarding_summary`), asset pool per (repo, family), workspace summary
(`reports/workspace`), and the task gate report (gate pass rates, failures by gate, tasks by unit count). The asset
report is family-agnostic: it reads the `Unit` envelope; operator comes from `features.op` (else `evidence.op`);
naturalization, equivalence and grounding rates are read from the optional evidence keys of
[05 §1.3](05-bugfix-family.md#13-unit-record-bugfix-payload) and shown as "—" when no unit carries them; capacity
is shown as the number of distinct exclusivity keys among validated units (the most units one variant can hold).
`envloom report onboarding|assets|workspace|tasks` reads JSON/JSONL files until the catalog backend is available.
Report JSON Schemas are not yet exported with `envloom schemas export`. Session, export and data-card reports come
with their phases.

| Report | When | Contents |
|---|---|---|
| Onboarding | per repo / per command | [03 §5](03-repo-onboarding.md#5-onboarding-report-per-repo) |
| Assets | per repo × family | units by source/op/observability, grounding rate and rejections by reason, naturalization acceptance rate, equivalence failures, review stats, capacity estimate |
| Run / materialization | per command | tasks built, gate failures by reason, timings |
| Session | periodic + on demand | θ trajectory with intervals; predicted vs observed pass rates; calibration metrics ([06 §6](06-difficulty-model.md)); share of zero-variance groups vs predicted; coverage (repos, units, families) over time; novelty/exploration adjustments; holdout gap; infra-error rate; prefetch hit rate; rollout cost if reported |
| Export / packet | per export | composition, splits, difficulty histograms per profile/policy, provenance, gates |
| **Data card** | per packet | intended use, sources and licenses, unit-class and family mix, diversity metrics (repos, modules, ops; cluster counts), pass-rate histograms per profile, LLM tiers used, human-review results, known limitations (memorization risk, Python-only), contamination notes, reproducibility instructions |

## 6. Duplicate / redundancy control

- Exact duplicates are impossible (content addressing).
- Near duplicates: task clusters by Jaccard similarity of unit sets ≥ 0.8 within a repo/family share a `cluster_id`;
  exports and teacher caps limit tasks per cluster; units shared by too many exported tasks are capped
  (`max_tasks_per_unit` [DEFAULT 3]) to prevent memorization of specific bugs.
