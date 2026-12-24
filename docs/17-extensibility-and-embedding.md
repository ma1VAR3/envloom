# 17 — Extensibility, embedding and usage modes

envloom is used in very different settings: a researcher on a laptop generating a few environments, a data vendor
building packets for clients, and **services built on top of envloom** that onboard many repositories for many
users and run training loops automatically. To serve all of them without forking, envloom keeps every
infrastructure dependency behind a small interface with a local default, and contains **no vendor-specific code**.
Decisions: [D-25](00-vision-and-decisions.md#d-25) to [D-34](00-vision-and-decisions.md#d-34).

## 1. Usage modes [DECIDED]

| Mode | Who | What they call | Model state |
|---|---|---|---|
| **Batch generation** | "Give me N environments for model M as it is now" | `ws.generate(profile, n, band, families, ...)` → calibrated tasks (and optionally a packet) | One fixed model; nothing evolves afterwards |
| **Online session** | A training loop | `ws.session(...)` → `TaskSource.next_batch` / `report` / `advance` ([08](08-api-and-integrations.md)) | Policy versions advance during training |
| **Export / import** | Data delivery, evals, other generators | `ws.export(spec)`, `ws.import_tasks(...)` | Snapshot |
| **Embedded** | A service built on envloom | Any of the above through the Python API, with its own storage, catalog, sandbox, job executor and event sinks plugged in (§2) | Any |

Batch generation is offline calibration ([13](13-evaluation-plan.md)) packaged as one call. It runs the teacher
against a fixed profile until it has `n` tasks whose predicted pass rate lies in the band, within a budget.
As built (Phase 3): `ws.generate(...) -> JobHandle` / `envloom generate`, a session driven by envloom's own runner;
"in the band" means the task's 90% predicted interval lies inside the band ± `margin`
([08 §1.2](08-api-and-integrations.md)).

**Out of scope for envloom:** multi-tenant orchestration (many users and sessions, quotas, scheduling across
customers), UIs, billing, and model training itself. envloom's guarantee in exchange: **no global mutable state**.
Any number of workspaces and sessions can run in one process or across many processes, each configured
independently. The only process-wide registry, task families, is read-only after start-up.

## 2. Pluggable interfaces [DECIDED shape; DEFAULT implementations]

Each interface is a `typing.Protocol` in the package, selected by config (`backends.*`, see
[12](12-config-reference.md)) or passed as an object to `Workspace.open(...)`. Third parties register
implementations through entry points (`envloom.storage`, `envloom.catalog`, `envloom.sandbox`, `envloom.executor`,
`envloom.sinks`), like task families.

| Interface | Responsibility | Default (in envloom) | Also supported in envloom | Embedders can plug in |
|---|---|---|---|---|
| **`Storage`** ([D-25](00-vision-and-decisions.md#d-25)) | Blobs and files of a workspace: repo sources, unit payloads, task directories, packets, LLM cache, event logs, snapshots | Local filesystem | Any **S3-compatible** object store (endpoint URL; credentials per workspace or from the library's credential chain), via `fsspec` | Any `fsspec` protocol (GCS, Azure, …) or a custom implementation |
| **`Catalog`** ([D-26](00-vision-and-decisions.md#d-26)) | Index and query over repos, units, variants, tasks, observations, exports | SQLite | **PostgreSQL** | Any SQL dialect via SQLAlchemy, or a custom implementation (e.g. a hosted SQLite-compatible service over HTTP) |
| **`SandboxBackend`** ([D-27](00-vision-and-decisions.md#d-27)) | Running containers for envloom's own work: onboarding test runs, validation gates, offline calibration rollouts | Harbor + local Docker | Harbor's cloud environment providers | Custom container platforms |
| **`JobExecutor`** ([D-28](00-vision-and-decisions.md#d-28)) | Running long operations (onboarding, asset building, batch generation, calibration) | In-process worker pool | — | External queues or workflow engines |
| **`EventSink`** ([D-29](00-vision-and-decisions.md#d-29)) | Receiving every event (session events, job progress, gate results, model updates, costs) | JSONL event log (always on for sessions, needed for replay) | Python callbacks; OpenTelemetry (optional extra) | Webhooks, message buses, metrics systems |
| **LLM / inference provider** ([D-30](00-vision-and-decisions.md#d-30)) | Build-time LLM calls and calibration rollouts | OpenRouter (OpenAI-compatible) | Any OpenAI-compatible endpoint (self-hosted vLLM, gateways, hosted inference APIs), Anthropic API, LiteLLM model slugs | Custom clients via the `LLMClient` protocol |

### 2.0 Backend resolution and factory convention [DEFAULT]

`envloom.plugins` resolves a backend `kind` to a factory in this order: (1) the built-in name table
(storage `local`, `s3`, plus any installed fsspec protocol; catalog by URL scheme: `sqlite`,
`postgresql`, and any other SQLAlchemy dialect through the generic SQL catalog; sandbox `harbor`,
`unsafe_local`; executor `inprocess`; sinks `callback`, `jsonl`), (2) the entry-point group
`envloom.<group>` (`storage`, `catalog`, `sandbox`, `executor`, `sinks`), matched by name, (3) an
import path `package.module:attribute`. Factories are called with keyword arguments:

| Group | Call |
|---|---|
| storage | `factory(url=<workspace location>, local_cache=<WorkingSetCache>, **options)`; options are `backends.storage.options` plus `WorkspaceCredentials.storage_options` |
| catalog | `factory(url=<catalog URL with {workspace} expanded>, **options)` (the kind is the URL scheme); options are `db_schema` / `table_prefix` (only when set) plus `WorkspaceCredentials.catalog_options` |
| executor | `factory(events=<EventBus>, **options)` (so jobs can publish `job_progress`) |
| sandbox, sinks | `factory(**options)` |

The built object must satisfy the group's Protocol (checked at build time). Storage options that
look like credentials (`key`, `secret`, `token`, `password`, `aws_secret_access_key`, …) and catalog
URLs with a password are refused in config, because config is stored in `envloom.yaml`; secrets
are passed per workspace instead (§2.5). `Workspace.init/open` build the catalog and sinks eagerly and the sandbox, executor and
LLM client on first use, so a missing optional backend (e.g. Harbor) only fails when it is needed.

### 2.1 Storage semantics
- **Content-addressed blobs** (`blobs/<sha256>`) are immutable and written put-if-absent. Small **mutable metadata**
  (e.g. a repo's status) lives in the catalog, not in storage, so object stores without atomic rename are safe.
- **Local working set:** Docker and Harbor need real directories. Envloom materializes what a job needs into a local
  cache directory (`resources.local_cache_dir`), keyed by content hash, and syncs results back to storage.
  Cache eviction is LRU-bounded (`resources.local_cache_max_gb`).
- Credentials are never stored by envloom. They are passed per workspace (`WorkspaceCredentials`, §2.5) or come
  from the storage library's standard credential chain.
- [DEFAULT] Cache entries are keyed by a fingerprint of the prefix (each object's relative key, size and the
  backend's ETag/checksum/modification time), so an unchanged prefix is served without downloading anything.
  Entries are created atomically (staging directory + rename), files are read-only, and modes are normalized
  (files starting with `#!` are executable, others not), since object stores keep no modes.
- [DEFAULT] Keys are relative POSIX paths; empty, `.`/`..` segments, leading `/` and backslashes are rejected.
  `list_keys(prefix)` matches a plain string prefix, like object stores.
- [DEFAULT] Local writes use temp file + fsync + rename. **Object stores never rename** (E-22): S3-compatible
  stores have no atomic rename (a "move" is copy + delete, and readers can see the intermediate state), so every
  write is one whole-object put to its final key (`pipe_file`; readers see the old or the new object, never a
  partial one). Multi-object results are committed without renames: content-addressed, write-once keys first
  (`blobs/<sha256>`, `tasks/<task_id>/`, whose ID is the content hash), then the catalog row, which is the commit
  point (`ws.materialize` uploads the task directory, then records the task; a crash in between leaves an
  unreferenced prefix that the next run overwrites with identical bytes). Staging directories and renames happen
  only on local disk (materialization scratch, working-set cache). The JSONL sink re-uploads the whole log as one
  object (§2.4). Tested by running the storage contract suite and a workspace flow on a filesystem that refuses
  rename, move and copy (and the full end-to-end flow on it under the `slow` marker).

### 2.1a Sandbox semantics [DEFAULT, Phase 1]
- **Two levels.** `exec(ExecRequest)` is a one-shot run: the request's `workdir` is *copied* (never
  bind-mounted) to `/work`, the command runs, `collect` paths are copied back. The **lifecycle API** is what a
  remote container runtime implements: `start(SandboxSpec) -> SandboxSession` (`image`, `cpus`, `memory_mb`,
  `network` default off, `env`, `max_lifetime_s`), and on the session `exec(command, cwd, env, timeout_s)`,
  `put(local, remote)`, `get(remote, local) -> bool` (false if missing) and an idempotent `stop()`; sessions are
  context managers. `envloom.sandbox.run_request` derives `exec(request)` from the lifecycle API, so one-shot runs
  behave identically on every backend.
- **Images.** `build(EnvironmentSpec)` builds and reuses content-addressed images (`envloom-<sha12>`);
  `pull(ref)` makes a pre-built registry image (`name@sha256:…`) available, recorded as `ImageRef.registry_ref`.
- **Failures.** Infrastructure failures are never exceptions in `exec`; they set `ExecResult.infra_error` to one
  of the fixed `InfraErrorKind` values ([02 §4.6](02-concepts-and-data-model.md)) plus a free-text `infra_detail`.
  Lifecycle calls raise `SandboxInfraError` (with `.kind`).
- **Requirement on every backend: network isolation.** A sandbox started with `network=False` MUST NOT be able
  to open outbound connections. `envloom.sandbox.check_network_isolation(backend, image)` starts such a sandbox,
  attempts TCP connections to public IPs and a DNS lookup, and returns a `GateResult`; backends must pass it
  before they are used for verifiers or onboarding runs. (The test-only `unsafe_local` backend fails it by design.)
- **Default backend** (`harbor`): local Docker via the docker CLI. A session is a detached `--rm` container whose
  main process is `sleep <max_lifetime_s>`, with `--network none`, CPU/memory/pids limits and `--pull never`;
  commands run through `docker exec` (a timed-out command is killed by PID and the session stays usable), files
  move with `docker cp`. Images need `/bin/sh` and `sleep`.

### 2.2 Catalog semantics
- The catalog is an **index**. Storage plus event logs remain sufficient to rebuild it (`envloom catalog rebuild`).
- Schema migrations are versioned (Alembic) and run explicitly (`envloom catalog migrate`).
- Writers use transactions. Session state stays single-writer per session ([01 §6](01-architecture.md#6-concurrency-and-process-model)).
- [DEFAULT] Rows store the full record as JSON text plus indexed filter columns (portable across dialects).
  Bulk writes are chunked (500 rows) and use `ON CONFLICT` on SQLite/PostgreSQL with a delete+insert fallback
  elsewhere. SQLite runs in WAL mode with a 30 s busy timeout. Alembic's version table is named
  `envloom_alembic_version` so a catalog can share a database with other applications. A default SQLite catalog
  inside a non-local workspace is a configuration error: set `backends.catalog.url`.
- [DEFAULT] **Scoping** (E-03): `backends.catalog.table_prefix` (e.g. `ws_a_`) names every table, index and the
  Alembic version table `<prefix><name>`; `backends.catalog.db_schema` places them in a database schema, created
  by `migrate` if missing (PostgreSQL and other dialects with schemas; refused on SQLite). Both may be combined.
  Migrations are scope-aware, so each scope migrates independently. Prefixes are lower-case identifiers of at
  most 24 characters, so every name stays within PostgreSQL's 63-character limit.

### 2.3 Jobs
`ws.onboard(...)`, `ws.build_assets(...)`, `ws.generate(...)`, `ws.calibrate(...)` return a **`JobHandle`**
(`job_id`, `status`, `progress`, `result()`, `cancel()`, `events()`), and do not block. `.wait()` gives blocking
behavior for scripts. Jobs are idempotent and resumable ([09 §6](09-reproducibility-and-caching.md#resumability)),
so an external executor may retry them safely.

[DEFAULT] Job IDs are `j-<ULID>`. Cancellation is cooperative (`reporter.cancelled`): a job that has not started
never runs, and a running job asked to cancel ends `cancelled` however it returns. Every status change and
progress report is published as a `job_progress` event. The in-process executor uses threads: jobs are mostly
I/O-bound (containers, object stores, LLM calls).

### 2.4 Events
One typed event stream (the event-log records in [02 §4.7](02-concepts-and-data-model.md) plus job and gate events)
fans out to all configured sinks. Sinks must not block the caller: delivery is asynchronous with a bounded buffer,
and a failing sink is logged and does not fail the operation. The JSONL session log is the system of record for
replay. Other sinks are best-effort.

[DEFAULT] The bus stamps a monotonic `seq` per bus (one bus per writer; sessions own theirs) and delivers on one
background thread. When the bounded buffer (10 000 events) is full the default policy is `block`
(back-pressure, so the system-of-record log never loses events); `drop` discards and counts instead. Failing
sinks are logged and counted per sink name. The JSONL sink writes canonical JSON lines; on local storage it
appends in place, on object stores it spools locally and uploads the whole log every N events and on close.
`ws.subscribe(fn)` attaches Python callbacks.

### 2.5 Per-workspace scoping and credentials [DEFAULT] (E-03)

Many workspaces may share one object store and one database, in one process or many:

- **Storage** is scoped by the workspace location: a directory locally, a key prefix on object stores
  (`s3://bucket/tenants/a/ws-1`). Every key of the workspace (config, repos, assets, tasks, sessions, LLM cache,
  `difficulty/global_prior.json`) lives under it. Each `FsspecStorage` builds its own filesystem object
  (`skip_instance_cache`), so workspaces never share clients, connections or listing caches.
- **Catalog** is scoped by `backends.catalog.table_prefix` and/or `db_schema` (§2.2). Each workspace has its own
  engine and connection pool.
- **Credentials** are passed per workspace as an object, never through process-wide state:

  ```python
  creds = WorkspaceCredentials(
      storage_options={"key": ..., "secret": ...},  # merged over backends.storage.options
      catalog_options={"password": ...},  # SqlCatalog(password=...); any kwargs for plugins
  )
  ws = Workspace.open("s3://bucket/tenants/a/ws-1", overrides=..., credentials=creds)
  ```

  They are handed to the backend factories only: never written to `envloom.yaml`, events, logs or task files,
  and their `repr` shows names, not values. Without them, libraries fall back to their own sources (the AWS
  credential chain, `PGPASSWORD`), which is convenient for the CLI and single-workspace processes. Embedders
  that need full control can still pass ready-made `storage=` / `catalog=` objects.
- The working-set cache (`resources.local_cache_dir`) is keyed by storage URL and content, so workspaces sharing
  a cache directory never see each other's entries; services that need disk isolation set a directory per
  workspace.

## 3. Repository sources and scale [DECIDED]

- **0 to hundreds of repositories** per workspace. A user may bring none and pick from a curated list, bring a few,
  or connect hundreds of private repositories.
- **Source kinds:** public git URL, private git URL (credentials from env or the system git credential helper; never
  stored), local path, archive, and **curated public repos** (a registry shipped with envloom of pre-vetted public
  Python repositories with pinned refs, license info and expected feasibility. `envloom repos curated list|add`).
- Each repo records **`visibility: public | private`**. It changes defaults: private code is unlikely to be
  memorized by pretrained models, so fork renaming ([D-24](00-vision-and-decisions.md#d-24)) defaults off for
  private repos, and license checks report rather than gate.
- **Scale requirements:** onboarding and asset building run as parallel jobs. The catalog must handle 10⁵–10⁶ units
  (Postgres recommended above ~100 repos). The teacher's candidate generation samples repos rather than scanning all
  of them ([07 §6](07-teacher-sampler.md#6-candidate-generation)).

## 4. Goals and family mix [DECIDED]

Users state a **goal**, and envloom derives the task-family mix from the goal **and** from what each repo
supports (its onboarding profile):

| Goal | Intent | Default family weights (before repo eligibility) |
|---|---|---|
| `bug_fixing` | Better at finding and fixing bugs | bugfix 0.7, testwrite 0.15, reconstruct 0.15 |
| `test_writing` | Better at writing strong tests | testwrite 0.7, bugfix 0.15, reconstruct 0.15 |
| `codebase_specialization` | A model that knows *these* codebases | reconstruct 0.4, testwrite 0.3, bugfix 0.3 |
| `general` | Broad SWE skill | equal weights over enabled families |

**Repo eligibility** comes from the profile ([03 §3](03-repo-onboarding.md)). Hidden-only, doc-grounded bugfix units
need prose docs (`api_doc_coverage`). Repos with little documentation, typical of private code, therefore get
mostly visible-detectable bug units and a larger share of test writing and reconstruction. A family is skipped for a
repo when its eligibility check fails; weights are renormalized per repo. Explicit `teacher.families_mix` overrides
the goal.

## 5. What embedders can rely on (stability contract)

- Public Python API (`envloom.*` names listed in `__all__`), persisted schemas (`schemas/*.schema.json` with
  `schema_version`), event types, and plugin protocols follow semantic versioning from v0.1. Breaking changes need
  a major (pre-1.0: minor) version bump and a CHANGELOG entry.
- Everything envloom stores is reachable through `Storage` and `Catalog`, never via hidden local paths.

## 6. Requirements from embedding services, by phase [DEFAULT]

Services built on envloom (a training platform that runs the session loop, its dashboards, its evaluation
pipeline) need the following. Each item is generic; none names a vendor. Multi-tenancy, training, evaluation as a
product, UIs and metrics stay outside envloom; envloom supplies the building blocks.

**Already delivered in Phase 1:** sandbox lifecycle with explicit network/resource fields and a network self-test
(§2.1a); one repo base image plus a thin whole-file overlay per task (`overlay.json`, [04 §3a](04-family-interface.md));
the fixed `infra_error_kind` list ([02](02-concepts-and-data-model.md)); callback and JSONL event sinks covering jobs and
gates (§2.4); a verifier contract that does not depend on Harbor (`tests/verify.py` reads `ENVLOOM_APP_DIR`,
`ENVLOOM_TESTS_DIR`, `ENVLOOM_LOG_DIR`, `ENVLOOM_BASE_DIR`; outputs `reward.txt` and `units.json`); per-family repo
eligibility as data (`Workspace.eligibility`, `envloom repos show`); family config schemas
(`envloom families config --schema`).

| ID | Requirement | Phase |
|---|---|---|
| E-01 | `envloom.sim` is public and documented: seeded simulated students with a configurable learning curve take task handles or variant specs and return `RolloutResult`s with per-unit outcomes. API: [13 §E1](13-evaluation-plan.md#sim). **Done** (Phase 2); `envloom.sim.SimulatedRunner` (Phase 3) wraps a student as a `Runner`, so calibration, batch generation and runner-driven sessions work on synthetic workspaces. | 2 |
| E-02 | A ready workspace without Docker or onboarding: a synthetic asset pool (units with features, stub tasks) that sessions, the difficulty model and the teacher run on. `envloom.sim.create_synthetic_workspace` ([13 §E1](13-evaluation-plan.md#sim)). **Done** (Phase 2); sessions with the bandit teacher run on it (Phase 3 exit test). | 2 |
| E-03 | Per-workspace scoping: storage under a prefix and catalog under a schema/table prefix per workspace; credentials passed per workspace, never process-wide; a test runs two workspaces in one process (D-34). **Done** (§2.5): location = key prefix, `backends.catalog.table_prefix` / `db_schema`, `WorkspaceCredentials`; `tests/workspace/test_scoping.py` runs two workspaces concurrently on one store and one database (local + SQLite, in-memory object store + SQLite, and S3-compatible + PostgreSQL under `docker`). | 2 |
| E-04 | The workspace-level difficulty prior never crosses workspaces unless explicitly imported. A later prior export/import file is keyed by base model and harness and holds no per-repo or per-unit data. **Done** for scoping: the prior is the storage key `difficulty/global_prior.json`, inside the workspace prefix (tested). Export file format specified in [06 §5.1](06-difficulty-model.md#prior-export); export/import itself is [LATER]. | 2 (export: later) |
| E-05 | Sessions resume after the owning process dies, from storage only (latest snapshot + event-log tail). **Done** ([09 §6.1](09-reproducibility-and-caching.md#resumability)): write-once log segments and snapshots under `sessions/<id>/`; tested by killing a session mid-run and resuming it in another workspace object, on local storage and on a store without rename. | 3 |
| E-06 | A single-writer lease per session (catalog row with holder, expiry and heartbeat); a second writer fails with a clear error until the lease expires or is released. **Done**: `sessions` table (migration 0002, honors `table_prefix`/`db_schema`), `SessionCatalog` protocol, `session.lease_ttl_s`, `SessionLeaseError`; a writer that lost its lease is fenced. | 3 |
| E-07 | `session.status()` returns versioned JSON (schema published): current ability with interval, predicted vs observed pass rates, zero-variance share, coverage, holdout gap, prefetch state, counts. **Done**: `SessionStatus`, `schemas/session_status.schema.json` ([08 §1.1](08-api-and-integrations.md)); also read-only without the lease (`ws.session_status`, `envloom session status`) and over HTTP. | 3 |
| E-08 | Pause, resume and stop, plus session budgets (`max_rollouts`, `max_cost_usd`); hitting a budget emits an event and stops proposing tasks. **Done**: `pause/resume/stop` (`session_state_changed`), `session.budgets.*` (`budget_exhausted`; cost from reported `usage.cost_usd`), also as `envloom session pause\|resume\|stop` and the HTTP `control` endpoint. | 3 |
| E-09 | `next_batch` never blocks on materialization when asked not to (`timeout=0` returns what is ready) and signals an empty buffer explicitly (return value and event). **Done**: `TaskBatch.status == "empty"` and `batch_delivered.status`; prefetch through the `JobExecutor`; substitution of unbuilt selections ([07 §7](07-teacher-sampler.md#prefetch)). | 3 |
| E-10 | Teacher settings (band, family mix, group size) can change mid-session as a logged event; replay stays valid. **Done**: `session.update_settings(...)` logs `teacher_settings_changed` with the complete settings and calls `Teacher.update_settings`. | 3 |
| E-11 | `trajectory_ref` convention: a URI, by default `trajectories/<session_id>/<rollout_id>.json` in workspace storage, in one documented trajectory format; external URIs are passed through untouched. Token-level data (token ids, logprobs) stays outside envloom. **Done** for the convention: `trajectories/<owner_id>/<rollout_id>.json` (owner = session ID in sessions), `envloom.schemas.trajectory_key` (each segment matches `[A-Za-z0-9][A-Za-z0-9._:-]{0,199}`, the runner's pattern), validated by `report` (sessions use the same helper; runner-driven sessions write trajectories under the session ID); file format: `envloom.schemas.Trajectory` ([08 §5.3](08-api-and-integrations.md#runner), JSON Schema exported), written by the built-in runner; owner = session or calibration run. | 3 |
| E-12 | Per-rollout verifier `signals` (tamper indicators etc.) are carried into `rollouts_reported` events. **Done**: `RolloutResult.signals` (copied from `units.json`), one `rollouts_reported` event per `report` call. | 3 |
| E-13 | The runner executes one rollout against an OpenAI-compatible endpoint and returns a `RolloutResult` and a trajectory ([08 §5](08-api-and-integrations.md#runner)). **Done**: `AgentRunner` (built-in `envloom-bash` agent on any `SandboxBackend`, verifier in a separate sandbox, caps, budget, infra retry, `llm_cost` per rollout), `ws.run_task`, `ws.calibrate`; tested offline with a fake OpenAI-compatible server and under `docker` on `HarborSandbox`. | 3 |
| E-14 | Cost and time estimate for a planned session as an API call (rollouts, materialization CPU). **Done**: `ws.estimate_cost(plan=calibrate\|generate\|session\|assets)` and `envloom cost estimate --plan` with sandbox and wall-clock hours, refined by measured rollouts and build times ([11 §4.2](11-quality-and-reports.md#cost-dry-run)). | 3 |
| E-15 | Machine-readable descriptions (title, help, range, default) of goals, families, knobs and config keys, so forms can be generated. **Done**: `envloom.introspect.describe()` / `envloom describe`, derived from the pydantic models ([08 §1](08-api-and-integrations.md)). Help text is only as complete as the models' docstrings; config fields without one have `help: null`. | 3 |
| E-16 | Reserved tasks and units: tasks in an exported packet (and their units) can be marked reserved; the teacher never proposes them or variants sharing their exclusivity keys for training. | 4 |
| E-17 | `predict()` for every task of a packet at a given policy version. | 4 |
| E-18 | Tasks can reference a pullable repo base image by digest; repo base images can be pushed to a registry with the digest recorded in the profile ([Q-11](15-open-questions-and-risks.md)). | 4 |
| E-19 | The curated registry as an API, with downloadable prebuilt asset-pool bundles. | 4 |
| E-20 | Private-repo credentials can be supplied by a callback; they are never stored or logged. | 4 |
| E-21 | Trainer adapters accept an externally owned session. | 4 |
| E-22 | S3-compatible stores without atomic rename are tested (write-once keys; no rename-based commits). **Done** (§2.1): object-store writes are single puts to final keys; commits go through write-once keys plus a catalog row; tested on a filesystem that refuses rename/move/copy. | 2 |

Parked: non-repository sources and single-step tasks without a sandbox (a neutral "source" concept, verifiers that
are not test suites). Recorded so the core vocabulary does not grow new repo-only assumptions.
