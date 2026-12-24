# Changelog

All notable user-visible changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-1.0: minor versions may break APIs).

## [Unreleased]

### Added
- Teacher `envloom.teacher.BanditTeacher` (docs/07): Thompson-sampling scoring (`mixed_group` / `variance`,
  soft band, novelty tiers with count decay and unit novelty, information bonus, cost), model-guided subset
  search with knob moves and an optional beam, greedy diverse batch selection under caps (task reuse, repo
  share, family share, explore floor), cold-start widening, holdout repos or module/unit holdout with few
  repos, eval-only holdout probes and a gap-driven exploration multiplier, prefetch targets with ability-drift
  lookahead, mid-session `update_settings`, exact JSON state round trip.
- `envloom.teacher.resolve_family_mix`: family shares from the goal, `teacher.families_mix` and repo
  eligibility (docs/17 §4).
- Batched difficulty queries: `IrtModel.predict_many` and `IrtPosteriorSample.pass_probabilities`, which
  also accept unhashed spec drafts.
- `envloom.sim.SimTeacherContext`, `run_teacher_loop` and the `UniformTeacher` / `BandStubTeacher`
  baselines: any teacher against simulated students without a workspace.
- Online sessions (`Workspace.session(name, policy_version=..., teacher=...)`, `envloom.session`): create or
  resume by name; `next_batch(n, timeout)` returns a `TaskBatch` with an explicit status (`empty` when nothing
  is ready, `paused`, `stopped`, `exhausted`); `report` (late results attributed to their policy version, infra
  errors excluded, duplicates ignored), `advance`, `predict`, `siblings`, `holdout_tasks` (eval-only probes),
  versioned `status()` (`schemas/session_status.schema.json`), `pause`/`resume`/`stop`, budgets
  (`session.budgets.max_rollouts`, `max_cost_usd`), `update_settings` for teacher settings, `snapshot`, `close`.
- Session event log as write-once segments plus write-once snapshots in workspace storage: sessions resume
  after a crash from storage alone (also on object stores without rename), and `Workspace.replay_session`
  recomputes every proposal and delivery from the log. New event types `batch_delivered`, `rollouts_reported`,
  `session_state_changed`, `budget_exhausted`, `teacher_settings_changed`; every event carries `session_id`.
- Single-writer session lease in the catalog (migration `0002`, `sessions` table; `session.lease_ttl_s`).
- Background prefetch of variants through the job executor with substitution of selected specs that are not
  ready yet.
- Sessions use `BanditTeacher` by default (`envloom.teacher.make_teacher`; a `TeacherFactory` takes the
  context, the teacher config and a derived seed). Teacher hooks are `Teacher` protocol methods with defaults
  in the `TeacherHooks` mixin: `substituted(selected, delivered)` (prefetch substitutions, applied while the
  logged `batch_delivered` event is replayed), `drain_adjustments()` (logged as `exploration_adjusted`) and
  `diagnostics()` (`SessionStatus.teacher`). Materialized held-out probe tasks are listed in the teacher's
  archive; eval-only results feed the teacher but not the difficulty model (docs/06 §2.4 [DEFAULT]).
- `RolloutResult.signals` (verifier signals, carried into `rollouts_reported`).
- Families can opt out of the common gates (`common_gates = False`); the `synthetic` family does, so
  `ws.materialize` works on synthetic workspaces with gates on.
- Built-in rollout runner `envloom.runner.agent.AgentRunner` (default `runner.harness: builtin`): a small bash
  agent that runs a materialized task on any `SandboxBackend` against an OpenAI-compatible endpoint (or the
  Anthropic API), with the network off in the agent sandbox, the model called from the host, step/timeout/context
  caps, a shared run budget, infra-error classification with one retry, per-rollout `llm_cost` events and the
  verifier in a separate sandbox. `HarborRunner` stays available as `runner.harness: harbor` (E-13).
- Trajectory format `envloom.schemas.Trajectory` (JSON Schema `schemas/trajectory.schema.json`) stored at
  `trajectories/<owner_id>/<rollout_id>.json` (`envloom.schemas.trajectory_key` / `is_trajectory_key`, also
  used by sessions) and referenced by `RolloutResult.trajectory_ref` (E-11).
- Offline calibration `ws.calibrate(profile, ...) -> JobHandle` and `envloom calibrate`: designed anchors (or a
  pluggable `CalibrationDesign`), budget-checked waves, results and trajectories recorded, the profile's ability
  fitted on a separate offline chain and stored under `calibrations/<run_id>/`; `ws.calibrated_ability()`,
  `ws.calibrations()`, `envloom calibrations`. Resumable by run ID.
- `ws.run_task(task_id, profile | "oracle" | "nop")` and `envloom tasks run` for spot-check rollouts.
- Cost and time estimates of planned operations: `ws.estimate_cost(plan=calibrate|generate|session|assets)`
  and `envloom cost estimate --plan ... -w ws`, with sandbox and wall-clock hours, refined by measured rollouts
  and materialization times (E-14).
- `envloom.introspect.describe()` and `envloom describe`: goals, families, knobs and config keys with title,
  help, type, range, default and JSON Schema, derived from the pydantic models (E-15).
- Config sections `runner` and `calibration`; `WorkspaceCredentials.inference_api_keys`;
  `envloom.llm.build_policy_model` for (uncached, untiered) calls of the model under evaluation.
- Difficulty model `irt_v1` (`envloom.difficulty.IrtModel`): unit-level IRT with one ability per policy
  version on a random-walk chain, hierarchical unit priors from features and repo offsets, sign-constrained
  knob effects, load term, task residual and rollout effect (Gauss–Hermite); composition rules `all`,
  `fraction`, `opaque`; online updates plus periodic L-BFGS MAP refits with Laplace uncertainty; correlated
  posterior samples for Thompson sampling; exact JSON state round trip. Unit features and family metadata
  come from a `UnitInfo` lookup.
- Per-task discounted Beta fallback and a misfit guard that blends it in when a group's rolling ECE exceeds
  `difficulty.max_ece`.
- Workspace-global difficulty prior `difficulty/global_prior.json` (feature weights, family parameters,
  repo-offset distribution; no per-repo or per-unit data).
- Calibration metrics, baselines (empirical rate, MoPPS-style Beta, logistic on n) and a time-split replay
  harness in `envloom.difficulty`.
- Runtime dependency: `scipy` (L-BFGS refit).
- `envloom.sim`: synthetic worlds (repos, units with features, ground truth following the difficulty
  model's structure, optional misspecification) and seeded simulated students with fixed, scheduled or
  learning-from-training ability curves that return `RolloutResult`s with per-unit outcomes (E-01).
- `envloom.sim.create_synthetic_workspace`: a ready workspace without Docker or onboarding, backed by the new
  `synthetic` family (stub tasks, entry point `synthetic`) (E-02).
- Storage backends: `LocalStorage` (atomic writes) and `FsspecStorage` for any fsspec URL, including
  S3-compatible stores (`envloom[s3]`), with an LRU-bounded local working-set cache for `materialize()`.
- `SqlCatalog` on SQLAlchemy Core: SQLite (WAL) by default, PostgreSQL via `envloom[postgres]`, shipped
  Alembic migrations, bulk upserts for large unit pools.
- Event bus with background delivery and isolated sink failures; JSONL and callback sinks; new event
  types `job_progress`, `gate_result` and `llm_cost`.
- In-process job executor with `JobHandle` (status, progress, wait, cooperative cancel).
- `envloom.plugins`: backends resolve from built-in names, `envloom.<group>` entry points or
  `module:attr` paths.
- LLM client with record/replay cache, per-family tier/role enforcement, budgets and cost events;
  OpenAI-compatible (OpenRouter default) and Anthropic providers. Config: `llm.pricing`,
  `llm.providers.*.api|timeout_s|max_retries`.
- `Workspace.init`/`Workspace.open` over pluggable backends, `accept`/`reject`/`set_holdout`, family
  contexts over real storage and catalog; `envloom init` and `envloom catalog migrate` commands.
- Phase 0 interface stubs: pydantic schemas for every persisted object (repo profile, unit, variant
  spec, task, target profile, rollout result, `units.json` verifier output, event log, packet
  manifest/lockfile, export spec), configuration models with YAML layering, the `Family` protocol
  with contexts and built-in composition rules, family registry with `envloom.families` entry
  points, and Protocols for the difficulty model, teacher, session/`TaskSource`, LLM client and
  runner. `Workspace` methods are explicit stubs naming their phase.
- Canonical JSON, content-addressed ID constructors, and derived-seed RNGs.
- `envloom schemas export` and generated JSON Schemas in `schemas/`.
- `.env.example` documenting the environment variables envloom reads.
- Config keys for v0.1 (docs/12): `backends` (storage, catalog, sandbox, executor, sinks), `goal`,
  `resources.local_cache_dir`/`local_cache_max_gb`, `teacher.holdout.min_repos_for_repo_holdout`,
  default `testwrite` and `reconstruct` family entries, and `teacher.families_mix: null` (derive the
  mix from the goal). `harbor.version` defaults to the pinned 0.27.0.
- Phase 1 contracts: `Storage`, `Catalog`, `SandboxBackend`, `JobExecutor`/`JobHandle`, `EventSink`/
  `EventBus` protocols; onboarding artifact schemas (`FunctionIndex`, `CoverageMap`); the `Mutant` type
  shared by mutation-based families; `Family.eligible()`; `RepoProfile.visibility`; family contexts now
  expose storage-backed repo artifacts and the sandbox. `UnsafeLocalSandbox` for Docker-free tests
  only; the `minilib` fixture repository.
- `envloom.mutation`: `LibcstMutantGenerator` with the twelve bugfix operators (formatting-preserving,
  one function per mutant, content-hashed IDs), `semantic_rewrite` (deterministic
  semantics-preserving rewrites for decoys and the testwrite brittleness check), and helpers to apply
  mutants, locate/replace functions and write unified diffs.
- The `bugfix` family (`envloom.families.bugfix.Bugfix`, entry point `bugfix`): resumable asset builds
  (killing tests from covering tests in batched sandbox runs, visible/hidden classification, two-judge
  doc grounding of hidden units, LLM naturalization with an equivalence check, decoy units, rejection
  reasons), knobs `stated_count`/`hint_level`/`decoys`, masked-unit dropping, and deterministic Harbor
  0.27.0 task directories with a separate no-network verifier writing `reward.txt`, `reward.json` and
  `units.json`.
- Thin task overlays: tasks carry only whole replacement files (`environment/overlay/`) plus an
  `OverlayManifest` (`overlay.json`) on top of one base image per repository; the stdlib-only
  `envloom.materialize.verifier_kit` (verifier, oracle patcher, `apply_overlay`, batched pytest runs)
  is copied into tasks.
- `envloom.gates` (build, leak scan, license, nop, oracle, run through the sandbox) and
  `envloom.materialize.pipeline.materialize_variant`, which materializes, runs common and family gates
  plus resources and determinism checks, and returns a `Task` record.
- `reconstruct` task family (docs/19): removable-function units validated in the sandbox, knobs
  `keep_docstring`, `keep_tests_visible`, `stub_style` (raise/pass/delete) and `hint_level`,
  deterministic Harbor 0.27.0 tasks, and gates for oracle, nop, determinism, per-unit observability
  and leaks.
- `testwrite` task family (docs/18): held-out mutant units from any `MutantGenerator`, knobs `scope`,
  `visibility` (white/black box), `existing_tests`, `hint_level` and `pass_threshold`, a verifier
  with clean-run, brittleness (semantics-preserving rewrite) and mutant-kill stages, and family
  gates. Both families register through the `envloom.families` entry points.
- Reports v0 (`envloom.reports`): JSON-first report models with deterministic Markdown rendering for
  onboarding/feasibility (per repo and multi-repo summary), asset pools per (repo, family), the
  workspace summary, and task gate pass rates; written to workspace storage or local files.
  CLI: `envloom report onboarding|assets|workspace|tasks` (JSON/JSONL inputs for now).
- Cost dry-run v0: a packaged, dated price table (spike S3 prices, marked "verify") and token
  assumptions, both overridable by file; estimates for rollouts (calibration or batch generation) and
  build-time LLM roles with low/high ranges and checks against `llm.budget_usd` and a user budget;
  `PricingRunnerCostEstimator` for `Runner.estimate_cost_usd`. CLI: `envloom cost estimate` (exits 1
  when over budget).
- `HarborSandbox` (backend kind `harbor`): content-addressed image builds, registry pulls and
  isolated sessions on local Docker (copy-in, no network by default, CPU/memory/pids limits, timeouts).
- Sandbox lifecycle API: `SandboxBackend.start(SandboxSpec) -> SandboxSession` (`exec`, `put`, `get`,
  `stop`), `SandboxBackend.pull(ref)`, `ImageRef.registry_ref`, and the `check_network_isolation`
  self-test every backend must pass.
- Fixed `InfraErrorKind` vocabulary for `infra_error_kind` in rollout results, `units.json` and sandbox
  results.
- `HarborRunner`: runs Harbor 0.27.0 (`oracle`, `nop`, or a target profile's agent and model) on a task
  and returns rollout results.
- Repository onboarding (`envloom.onboarding.onboard_repo`): git/local/archive/PyPI/curated sources,
  license detection, fork renaming, offline environment and repo base images, flaky detection,
  per-test coverage map, function and docs indices (`DocPassage`), seeded visible/hidden split,
  feasibility scoring and reports; resumable and deterministic. `repo_asset_version(profile)`,
  `ensure_repo_image`, `strip_hidden_tests`.
- Curated registry of 10 pinned public Python repositories (`list_curated`, `get_curated`,
  `curated:<name>` refs).
- `RepoProfile.artifact_sha256` and image fields on `RepoProfile.env`.
- Workspace operations: `Workspace.onboard` and `Workspace.build_assets` run as jobs,
  `Workspace.eligibility`, `Workspace.sample_specs` (random valid variant specs until the teacher
  lands) and `Workspace.materialize` (stores `tasks/<task_id>/`, records the task, publishes
  `gate_result` and `materialized`/`materialize_failed` events). Pool summaries go to
  `assets/<repo_id>/<family>/pool.json`.
- CLI: `envloom onboard`, `envloom repos list|show|accept|reject|holdout|curated`,
  `envloom assets build`, `envloom tasks sample|materialize|show`, `envloom families list|config`,
  and `-w/--workspace` for `envloom report onboarding|assets|workspace`.
- Installed families are found without a start-up call (entry points load on first lookup).
- One verifier/oracle contract for all families: `solution/solve.sh` and `tests/verify.py` read
  `ENVLOOM_APP_DIR`, `ENVLOOM_TESTS_DIR` and `ENVLOOM_LOG_DIR` (Harbor paths by default).
- Per-workspace scoping (docs/17 §2.5): `backends.catalog.table_prefix` and `backends.catalog.db_schema`
  let many workspaces share one database (scope-aware Alembic migrations, one version table per
  scope); `WorkspaceCredentials` passes storage and catalog secrets per workspace to
  `Workspace.init/open(..., credentials=...)` without storing them; `SqlCatalog(password=...,
  db_schema=..., table_prefix=...)`.
- Spec for the later difficulty-prior export file, keyed by base model and harness (docs/06 §5.1).
- `Workspace.difficulty_model()`: an `IrtModel` wired to the workspace (`WorkspaceUnitInfo`: unit
  features via `Family.unit_features`, composition rule, knob directions and `Literal` knob level order
  via the family registry), starting from `difficulty/global_prior.json` when present;
  `Workspace.save_difficulty_prior()` / `load_difficulty_prior()`; `model_updated` events for online
  updates and refits (`IrtModel(on_report=...)`).
- `envloom.sim.experiments` (E1 runner: recovery, calibration on unbuilt variants and a held-out repo,
  prequential tracking of a learning student, all against baselines and ground truth) and
  `scripts/e1_simulated_students.py` (sweeps); results in `docs/spikes/E1-simulated-students.md`.
- `envloom.sim.curriculum.run_curriculum`: a stub teacher loop (one Thompson draw per proposal, band
  selection with nearest-to-band fallback) and the uniform baseline, on a synthetic workspace.
- Batch generation `ws.generate(profile, n, band=..., budget_usd=...) -> JobHandle` and `envloom generate`:
  a teacher-driven session for the profile, run by the workspace's runner, until `n` built tasks are
  confidently in the band (90% interval inside the band ± `margin`) or the budget, round or task limits stop
  it; resumable by run ID, results under `generations/<run_id>/` (`GenerateResult`).
- `TeacherDesign`: calibration anchors chosen by the teacher at the profile's frontier for the
  `frontier_eval` and `sft_harvest` presets (`envloom.calibration.default_design`).
- Runner-driven sessions (`envloom.session.driver`: `run_batch`, `run_probes`, `estimate_batch_cost`):
  envloom's runner acts as the trainer; rollout costs reach the session budget through `usage.cost_usd`.
- `ws.session(..., ability_prior=(mean, sd), background=...)` (start a chain from a calibration; run
  prefetch inline), read-only `ws.session_status(name)` / `envloom.session.peek_session_status`.
- `envloom.sim.SimulatedRunner`: a `Runner` that answers rollouts of synthetic stub tasks with a
  simulated student (sessions, calibration and generation on synthetic workspaces without a model).
- HTTP service `envloom serve --session NAME ...` (extra `envloom[http]`, FastAPI/uvicorn;
  `envloom.service.create_app`): propose, report, advance, holdout, control, status, task tarballs and
  predictions under `/v1`, bearer token from the env var named by `session.http.token_env`, loopback by
  default, OpenAPI at `/openapi.json`.
- CLI: `envloom session start|status|list|pause|resume|stop|replay` and `envloom replay --session`.
- `envloom.families.base.KNOB_DRIVEN_KINDS` (unit kinds that knobs add, e.g. decoys), shared by
  `sample_specs`, the teacher and session manifests.
- `scripts/e2_unbuilt_variants.py`: E2 design, budgeted runs, evaluation vs baselines and a free fake mode.

### Changed
- `Workspace.sample_specs` fills in every knob default (like the teacher), so a variant has one ID
  wherever it comes from; IDs of variants sampled before differ.
- Calibration skips variants that build the same task as an earlier one (a family can drop masked units)
  and records the built spec; sessions log the built spec in `materialized` events.
- `Session` protocol: `snapshot()` returns a storage key; new `holdout_tasks`, `status`, `pause`, `resume`,
  `stop`, `update_settings`. `TaskHandle` gains `ref` (storage key of the task directory).
  `Workspace.session` takes `teacher=` and `holder=`, and `policy_version` only when creating.
- Teacher RNG scopes no longer include the session ID: `("teacher", "proposal", k)` with the session seed.
- Catalog URLs with a password are refused in configuration (it is stored in `envloom.yaml`); pass
  the password through `WorkspaceCredentials(catalog_options={"password": ...})` or `PGPASSWORD`.
- Credential-like storage options are refused by `envloom.plugins.build_storage` (configuration)
  instead of the fsspec factory, so per-workspace credentials can reach the factory.
- `FsspecStorage` builds its own filesystem instance (`skip_instance_cache`), so workspaces never
  share fsspec clients or listing caches.
- testwrite and reconstruct build units through the shared verifier-kit batch runner (the separate
  in-sandbox driver was removed): per-test timeouts derived from the clean run, parallel validation
  containers (`build_workers`), and an optional `max_functions` cap.
- One verifier harness (`envloom.gates.harness`) for every family: it emulates Harbor's separate
  verifier container (only declared `artifacts` are uploaded) and checks overlay hashes; the
  testwrite/reconstruct copy of the runner was removed.
- `testwrite` writes agent tests to `tests/generated/` (was `tests/envloom_generated/`).
- All families use the onboarding repo asset version (`envloom.onboarding.repo_asset_version`).
- `WorkspaceContext.repo_image` returns the repo base image built by onboarding.
- Default LLM provider is OpenRouter (`OPENROUTER_API_KEY`), so one key covers Claude and open models;
  the direct Anthropic provider remains available.
- Default `difficulty.priors.tau_per_1k_steps` is 1.0 (was 0.05, which pinned every policy version's
  ability to its first version's); chosen with E1 (docs/spikes/E1-simulated-students.md).
- Default `difficulty.quadrature_nodes` is 8 (was 16): E1 found no difference between 4 and 32 nodes, and
  refits and predictions take about half as long.

### Fixed
- reconstruct declares `keep_tests_visible` as `harder_up` along its level order (`all → partial → none`);
  it was `harder_down`, the wrong sign for the difficulty model's ordinal knob encoding.
- Per-test timeouts in the verifier kit work without `pytest-timeout` (looping mutants no longer
  hold a batch until its total timeout).
- Copies of read-only working-set trees are writable.
- Leak scans (bugfix, testwrite) compare hidden tests class-qualified, including methods inherited
  within the module; same-named methods of other classes no longer fail valid tasks.
- testwrite/reconstruct verifiers derive junit node IDs from `classname`, so unittest tests whose
  methods live in a package base class are graded (every Python-Markdown test counted as a regression).
- Build-time test runs stop at the first per-test timeout and report `timeout` (a looping candidate
  no longer runs every covering test into the limit; it is rejected either way).
- testwrite oracles only relocate killing tests that work from `output_dir`; units without such a
  test are rejected at build time instead of producing invalid tasks.
- testwrite and reconstruct verifiers enforce the per-test timeout without `pytest-timeout`, like
  the bugfix kit (looping agent code no longer holds the verifier until its total timeout).
- The reconstruct verifier runs the onboarded suite files and continues past collection errors; one
  uncollectable module (e.g. missing submodule data) no longer turns every test into a regression.
- Test runners no longer pass `-o pythonpath=…`, which crashes pytest < 8 on repositories without a
  pytest ini section (every test of such a repo, e.g. tomlkit, failed on clean code).
- Bugfix asset builds derive the per-test timeout from the clean baseline run (min 10 s) and reject
  mutants whose tests hang instead of counting the hang as a kill (minilib default build: 490 s → 90 s).
- The verifier kit and the reconstruct verifier run exactly the onboarded tests. Tests that are in the
  same files but were never onboarded (e.g. thousands of stress parametrizations) are deselected, so
  they no longer exceed the clean-run timeout.
- Onboarding replaces symlinks in the fork with copies of their in-tree targets, or drops them.
  Storage drops symlinks, so the stored fork hashed differently and every env image rebuild
  was rejected.
- Gate emulation adds the files the repo base image build writes under `/app` (e.g. an
  install-time `_version.py`, recorded as `base/generated.json`). Version-check tests no longer
  fail the oracle gates.
- testwrite withholding removes an inherited test from the base class that defines it, as
  onboarding does for hidden tests. Mixin tests (dateutil's `TzFoldMixin`) no longer leak.
- Test groups put an overriding test method in the group of the base definition it overrides.
  Hiding only the override left the node ID collecting the base method (pyparsing's packrat
  test classes), which failed the bugfix leak gate.
- testwrite oracle files drop unittest `runTest` methods that are not oracle tests. pytest
  collects them, so they ran in the oracle's clean run.

### Removed
- `resources.docker_backend` (replaced by `backends.sandbox`).

## [0.0.1] - 2026-11-30

Placeholder release to reserve the package name. No functional features yet.

### Added
- Repository scaffolding: packaging (`pyproject.toml`, hatchling + hatch-vcs), `envloom` CLI stub, CI
  (lint, types, tests on Python 3.11–3.14, build), release workflow with PyPI Trusted Publishing,
  contributor and agent guides (`AGENTS.md`, `CONTRIBUTING.md`).
- Phase 0 specification in `docs/`.
