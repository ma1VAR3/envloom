# 01 — Architecture

## 1. The two phases of work

| Phase | Depends on the model? | Cost | When | Components |
|---|---|---|---|---|
| **A. Onboarding** (env build, test inventory, flaky reruns, coverage map, docs index, function index, license check, rename) | No | CPU, once per repo | Up front | `onboarding` |
| **B. Asset building** (unit pools: candidate units, killing tests, grounding, naturalization, unit features) | No | CPU + optional build-time LLM | Up front, cached | `families.<f>.assets` |
| **C. Materialization** (compose units + knobs → Harbor task; validate) | No | Seconds–minutes CPU, cached forever | **On demand** (prefetched) | `materialize`, `gates` |
| **D. Rollouts** | **Yes** | Expensive; goes stale | **During training, run by the trainer** (online) or by our calibration runner (offline) | trainer / `calibrate` |
| **E. Learning & selection** (update difficulty model, propose next tasks) | Uses D's results | Cheap CPU | Online, every report/propose | `difficulty`, `teacher` |

The key architectural consequence of [D-04](00-vision-and-decisions.md#d-04): A–C are model-independent and
cacheable; D is someone else's compute in online mode; E is cheap. The tool never needs its own inference
budget except in offline calibration.

## 2. End-to-end flow

```
               ┌──────────────── offline, model-independent ────────────────┐
repos ──► onboard (parallel) ──► feasibility report ──► accept/reject ──► build assets (unit pools)
                                                                                  │
                                                                                  ▼
                                                                          TASK SPACE
                                                     (repo × family × unit subset × knobs; lazily materialized)
                                                                                  │
          ┌───────────────────────────── online session (training run) ──────────┴──────────────┐
          │  teacher.propose(n) ──► materialize (cache / prefetch buffer / on demand) ──► gates  │
          │        ▲                                                       │                     │
          │        │                                              Harbor task handles            │
          │  difficulty model update ◄── report(rollout results, policy_version) ◄── trainer    │
          │        ▲                                                                             │
          │  advance(policy_version)                                                             │
          └──────────────────────────────────────────────────────────────────────────────────────┘
                                                                                  │
                                    export spec ──► lockfile ──► immutable PACKET (tasks, manifest,
                                                                   model snapshot, variant graph, reports, data card)

offline mode (alternative to the session): calibrate against reference profiles with our own rollout runner,
then export packets.
```

## 3. Components

| Component | Responsibility | Spec |
|---|---|---|
| `workspace` | Directory layout, catalog (SQLite), locking, content-addressed storage | [02](02-concepts-and-data-model.md) |
| `onboarding` | Repo → `RepoProfile` + base image + indices + feasibility report | [03](03-repo-onboarding.md) |
| `families` | Plugin registry; each family implements the contract in [04](04-family-interface.md) | [04](04-family-interface.md), [05](05-bugfix-family.md) |
| `materialize` | Variant spec → Harbor task dir; content addressing; build workers; prefetch buffer | [04](04-family-interface.md), [07](07-teacher-sampler.md#prefetch) |
| `gates` | Deterministic validation (oracle/nop, determinism, leakage, per-unit observability, anti-hacking probes) | [11](11-quality-and-reports.md) |
| `runner` | Executes rollouts for offline calibration and gate checks; wraps Harbor; pluggable backends | [08](08-api-and-integrations.md#runner) |
| `difficulty` | Unit-level IRT model, Beta fallback, features, predictions, calibration metrics | [06](06-difficulty-model.md) |
| `teacher` | Candidate generation, scoring, batch selection, coverage, overfitting detector | [07](07-teacher-sampler.md) |
| `session` | Online session state, `TaskSource`, `report`, `advance`, event log, snapshots | [08](08-api-and-integrations.md) |
| `integrations` | Adapters: SkyRL, verifiers/prime-rl, OpenEnv, TRL, HTTP server | [08](08-api-and-integrations.md#adapters) |
| `llm` | Provider-agnostic LLM client with record/replay cache and tier enforcement | [10](10-llm-usage-tiers.md), [09](09-reproducibility-and-caching.md) |
| `export` | Export specs, lockfiles, packets, HF dataset export, importers | [08](08-api-and-integrations.md#export) |
| `reports` | Onboarding/asset/session/export reports, data card, cost dry-run, review queue | [11](11-quality-and-reports.md) |
| `sim` | Simulated students and replay harness for testing the difficulty model and teacher offline | [13](13-evaluation-plan.md) |
| `cli` | `envloom …` commands mirroring the Python API | [08](08-api-and-integrations.md#cli) |
| `storage` | `Storage` protocol; local and S3-compatible implementations (fsspec); local working-set cache | [17 §2.1](17-extensibility-and-embedding.md) |
| `catalog` | `Catalog` protocol; SQLAlchemy Core implementation for SQLite and PostgreSQL; migrations | [17 §2.2](17-extensibility-and-embedding.md) |
| `sandbox` | `SandboxBackend` protocol; Harbor + Docker implementation | [17 §2](17-extensibility-and-embedding.md) |
| `jobs` | `JobHandle`, `JobExecutor` protocol; in-process executor | [17 §2.3](17-extensibility-and-embedding.md) |
| `events` | Event bus, `EventSink` protocol; JSONL, callback and OpenTelemetry sinks | [17 §2.4](17-extensibility-and-embedding.md) |

**Dependency rule:** `core` packages (`workspace`, `difficulty`, `teacher`, `session`, `materialize`, `gates`,
`export`, `reports`) MUST NOT import from a specific family. Families depend on core, never the reverse.

## 4. Package layout [DEFAULT]

```
envloom/
  pyproject.toml
  src/envloom/
    __init__.py            # public API re-exports
    errors.py              # EnvloomError hierarchy
    ids.py                 # canonical JSON, content hashes, ID constructors (02 §2)
    seeding.py             # derived seeds / RNGs (09 §2)
    schemas/               # pydantic models of every persisted/API object (02 §4); JSON Schemas -> /schemas
    config/                # pydantic config models + YAML loading + presets/
    workspace/             # Workspace facade, layout (keys inside Storage)
    storage/               # Storage protocol; local + S3-compatible (fsspec); local working-set cache
    catalog/               # Catalog protocol; SQLAlchemy Core (SQLite, PostgreSQL); migrations
    sandbox/               # SandboxBackend protocol; Harbor + Docker implementation
    jobs/                  # JobHandle, JobExecutor protocol, in-process executor
    events/                # event bus, EventSink protocol; JSONL, callback, OpenTelemetry sinks
    onboarding/            # fetch, license, env build, tests, flaky, coverage, docs index, fn index, rename
    families/
      base.py              # Family protocol, contexts, Gate, CompositionRule, RewardDistribution
      composition.py       # built-in composition rules (all, fraction, k_of_n, opaque)
      registry.py          # registration + `envloom.families` entry-point discovery
      bugfix/              # v1 family (assets, mutators, naturalize, grounding, materialize, verifier template)
      testwrite/           # v0.1: tests scored by held-out mutation kill rate (docs/18)
      reconstruct/         # v0.1: re-implement removed functions (docs/19)
      detect/              # test-only family (reuses bugfix units)
      imported/            # opaque Harbor tasks as single-unit family
    mutation/              # mutant type + libcst mutation operators shared by bugfix and testwrite (a library,
                           # not a family; the core does not import it)
    materialize/           # builders, workers, prefetch buffer
    gates/                 # validation gates and anti-hacking probes
    runner/                # Harbor wrapper, backends, offline calibration
    difficulty/            # IRT model, Beta fallback, features, inference, metrics
    teacher/               # candidates, scoring, selection, coverage, overfit detector
    session/               # Session, TaskSource, events, snapshots
    integrations/          # skyrl.py, verifiers.py, openenv.py, trl.py, http_server.py
    llm/                   # client, providers, record/replay cache, tiers
    export/                # specs, lockfiles, packets, hf export, importers
    reports/               # markdown/json reports, data card, cost estimator, review queue
    sim/                   # simulated students, replay
    cli/                   # typer app
  tests/
  schemas/                 # generated JSON Schemas (`envloom schemas export`), kept in sync by a test
  docs/                    # this spec
```

## 5. Tech stack [DEFAULT]

| Concern | Choice | Reason |
|---|---|---|
| Python | ≥ 3.11 | Typing features; matches target-repo tooling |
| Packaging | `uv` + `pyproject.toml` | Fast, lockfile, reproducible |
| Data models | pydantic v2 | Validation + JSON schema export for the HTTP API |
| CLI | typer | Mirrors the Python API with little code |
| Catalog | SQLAlchemy Core: SQLite (WAL mode, default) and PostgreSQL (`envloom[postgres]`); Alembic migrations | Zero-ops by default; scales to hundreds of repos and concurrent jobs (D-26) |
| Content store | `fsspec`: local filesystem (default) or any S3-compatible object store (`envloom[s3]`); SHA-256 addressed | Shared, durable storage without forking (D-25) |
| Event log | JSONL, append-only, one file per session (+ periodic snapshots) | Replayable, mergeable across workers |
| Code transforms | `libcst` | Preserves formatting/comments; needed for natural-looking mutations and renames |
| Coverage | `coverage.py` with dynamic contexts per test | Maps tests ↔ lines/functions |
| Test runner | `pytest` (adapter interface for others later) | Ubiquitous in target repos |
| Containers | Docker via Harbor; Harbor backends for cloud sandboxes | [D-03](00-vision-and-decisions.md#d-03) |
| Numerics | numpy, scipy (optimization, sparse) | Difficulty model inference without heavy deps |
| HTTP server | FastAPI + uvicorn (optional extra) | Typed endpoints from pydantic models |
| LLM clients | `httpx` speaking OpenAI-compatible chat completions (OpenRouter default, vLLM, gateways) and the Anthropic Messages API, behind our `llm` interface | Tiered usage + record/replay; no vendor SDKs; tests inject a mock transport |
| Logging/metrics | stdlib logging; optional W&B / MLflow sinks | Labs already use these |

Optional extras: `envloom[s3]`, `envloom[postgres]`, `envloom[otel]`, `envloom[http]`, `envloom[skyrl]`, `envloom[verifiers]`, `envloom[openenv]`, `envloom[trl]`,
`envloom[wandb]`.

## 6. Concurrency and process model

- Onboarding, asset building and materialization run in a **worker pool** (processes; Docker-bound jobs limited
  by `resources.max_parallel_containers`). Every job is idempotent and keyed by its content hash, so crashes
  resume by re-running ([09](09-reproducibility-and-caching.md#resumability)).
- The **session** is single-writer: one process owns the event log and the model state. Multiple trainer workers
  report through the library (in-process) or the HTTP server; reports are serialized by the session.
- Distributed trainers that cannot reach one session process MAY write per-worker event logs; the session merges
  them by `(timestamp, worker_id, seq)` on load. Decisions are still deterministic given the merged order.

## 7. Online vs offline mode summary

| | Online (primary) | Offline |
|---|---|---|
| Who runs rollouts | The user's trainer | `envloom calibrate` via Harbor with configured profiles |
| Difficulty model fed by | `report()` from training | Calibration rollouts |
| Output | Task handles streamed to trainer; event log; session reports | Packets (immutable) with model snapshot and sampler state |
| Uses | RL training | Eval sets, vendor deliverables, SFT trajectory harvesting, cold-start priors |
