# 02 — Concepts and data model

All persistent objects are pydantic models serialized as JSON (or rows in the catalog). Every schema carries
`schema_version: int`. Field lists below are normative for Phase 0 stubs; implementers MAY add fields but MUST
NOT change meaning.

## 1. Glossary

| Term | Meaning |
|---|---|
| **Workspace** | A directory holding everything: config, catalog, repos, assets, tasks, sessions, exports, caches |
| **Repo** | One onboarded repository at a pinned version |
| **RepoProfile** | Result of onboarding: environment, tests, flaky set, coverage, indices, license, feasibility |
| **Asset pool** | Per (repo, family): the set of validated units plus shared indices |
| **Unit** | The smallest gradeable piece a family composes (a planted bug, a held-out mutant, a removed function…) |
| **Knob** | A discrete or continuous setting of a variant other than its unit set (hint level, stated count, decoys…) |
| **Variant spec** | `(repo, family, unit set, knob values)` — a point in the task space; cheap, not yet built |
| **Task** | A materialized, validated Harbor task directory for one variant spec |
| **Task space** | All variant specs reachable from all asset pools under the constraints |
| **Policy version** | Opaque string identifying the model state that produced a rollout (`step-1200`, a hash, a model name) |
| **Target profile** | Model + harness + endpoint + limits used for offline calibration |
| **Rollout result** | Outcome of one attempt: reward, per-unit outcomes, regressions, infra error, cost, policy version |
| **Session** | One online attachment to a training run: config, seed, event log, model state |
| **Teacher** | The component that proposes which tasks to run (and creates them) |
| **Packet** | An immutable export: tasks + manifest + model snapshot + variant graph + reports |
| **Band** | Target pass-rate interval for proposals, e.g. `[0.25, 0.75]` |
| **Group size G** | Rollouts per task per training step (GRPO group); used in learning-value scoring |

## 2. Identifiers

| Object | ID format | Derivation |
|---|---|---|
| Repo | `r-<slug>-<sha8>` | slug from name; sha8 = first 8 hex of SHA-256 over (source URL, pinned ref, source archive hash) |
| Repo asset version | `ra-<sha12>` | `envloom.onboarding.repo_asset_version(profile)`: hash of the content-defining profile fields (repo_id, pinned source, visibility, fork, env/image identities, split seed/ratio, artifact hashes) + `ONBOARDING_VERSION`; excludes status, holdout, timings, retrieval time, tool version and measurements |
| Unit | `u-<sha12>` | hash of (repo asset version, family, unit payload — e.g. final patch, metadata that affects behavior) |
| Variant spec | `vs-<sha16>` | hash of canonical JSON `{repo_asset_version, family, family_version, sorted unit ids, knobs}` |
| Task | `t-<sha16>` | hash of the materialized directory tree (sorted paths + file bytes), excluding volatile files |
| Session | `s-<ulid>` | ULID (time-sortable); the seed is separate |
| Calibration run | `c-<ulid>` | ULID (time-sortable); [08 §5.4](08-api-and-integrations.md#runner) [DEFAULT] |
| Export/packet | `p-<name>-<sha12>` | hash of lockfile |
| Event | `(session_id, seq)` | monotonically increasing per writer |

Canonical JSON: UTF-8, sorted keys, no insignificant whitespace, floats formatted with `repr` of Python float.

A variant spec maps to exactly one task ID once materialized (recorded in the catalog). If materialization is
re-run with identical inputs it MUST produce the identical task ID ([09](09-reproducibility-and-caching.md)).

## 3. Workspace layout

The layout below is a set of **keys inside the workspace's `Storage`** ([D-25](00-vision-and-decisions.md#d-25)),
which is a local directory by default and may be an S3-compatible bucket prefix. The catalog lives in the
configured `Catalog` backend ([D-26](00-vision-and-decisions.md#d-26)). `catalog.sqlite` appears in the
workspace only with the default SQLite catalog.

```
ws/
  envloom.yaml                    # workspace config (see 12-config-reference.md)
  catalog.sqlite                  # index of everything below
  repos/<repo_id>/
    profile.json                  # RepoProfile
    source/                       # pristine pinned source (read-only)
    fork/                         # renamed fork, clean ("gold") state
    env/                          # env image: Dockerfile (context = fork/), lock.txt, setup.json
    base/                         # repo base image: Dockerfile (FROM env image), context/ (fork w/o hidden tests)
    indices/                      # function_index.json, coverage_map.json, tests_{all,visible,hidden}.txt,
                                  # docs_index.jsonl (envloom.schemas.assets; coverage.sqlite optional)
    reports/onboarding.md|json
  assets/<repo_id>/<family>/
    pool.json                     # pool metadata, generator version, stats
    units.jsonl                   # Unit records
    payload/<unit_id>/            # family-specific payload (patch, fix patch, evidence)
    reports/assets.md|json
  tasks/<task_id>/                # Harbor task directory (content addressed, immutable)
  sessions/<session_id>/          # every key write-once (09 §6.1)
    session.json                  # SessionRecord (identity, seed, config hash)
    config.yaml                   # frozen effective config
    context.json                  # the teacher's frozen view (repos, eligible families, archive)
    global_prior.json             # difficulty prior at creation (if any)
    events/<first_seq>.jsonl      # append-only event log, one segment per session call
    snapshots/<next_seq>.json     # model + teacher + session state snapshots
    reports/
  calibrations/<run_id>/          # plan.json, result.json (ability, cost, per task), model.json (08 §5.4)
  trajectories/<owner_id>/<rollout_id>.json   # Trajectory of a rollout run by envloom (08 §5.3, E-11)
  exports/<packet_id>/            # immutable packets
  cache/
    llm/<sha>.json                # LLM record/replay
    builds/                       # docker layer cache bookkeeping, gate results
  review/                         # human review queue (items + verdicts)
```

## 4. Schemas

> Implemented as pydantic models in [`src/envloom/schemas/`](../src/envloom/schemas/) (JSON Schemas generated into
> `/schemas`). The code is normative for exact types and validators; this section explains intent. If they
> disagree, fix one of them in the same PR. Field additions made during Phase 0: `RepoProfile.name`,
> `PolicyAdvanced.parent_version`, `ProposalPayload.policy_version`, `MaterializeFailed.reason`,
> `VerifierOutput.signals`, `RepoProfile.visibility` (Phase 1); `RolloutResult.signals`, event `session_id`, `SessionStartedPayload.name/resumed`, `ProposalPayload.eval_probes`, `MaterializedPayload.spec` (Phase 3); `TestSplit` stores file references (`visible_file`, `hidden_file`) rather than inline lists.

### 4.1 RepoProfile
```
RepoProfile:
  schema_version: int
  repo_id: str
  source: {url: str, ref: str, archive_sha256: str, retrieved_at: datetime}
  license: {spdx: str, files: [str], permissive: bool, notes: str}
  python: {version: str, requires: [str]}           # pinned dependency set (lock)
  fork: {namespace: str, rename_map: {old: new}}    # D-24
  env: {base_image_digest: str, dockerfile_sha256: str, network: "none"|"allowlist",
        env_image_tag, repo_image_tag, repo_image_digest, repo_dockerfile_sha256}   # 03 §2 step 3
  tests: {runner: "pytest", total: int, collected_ids_file: str, runtime_s: float,
          flaky: [test_id], excluded: [test_id], clean_pass_rate: float}
  split: {visible: [test_id] | file_ref, hidden: [test_id] | file_ref, seed: int, ratio: float}
  coverage: {db: str, line_rate: float, per_test_contexts: bool}
  docs: {index_file: str, passages: int, sources: ["sphinx"|"markdown"|"docstrings"|...],
         api_doc_coverage: float}                    # fraction of public functions referenced in docs
  functions: {index_file: str, count: int, public: int}
  size: {loc: int, files: int, modules: int}
  feasibility: {score: float, checks: [{name, passed, value, threshold, note}], recommendation: "accept"|"review"|"reject"}
  visibility: "public"|"private"                    # docs/17 §3 (renaming and license defaults)
  status: "onboarded"|"accepted"|"rejected"|"failed"
  holdout: bool                                     # D-09: reserved for overfitting detection
  timings: {...}; tool_version: str
  artifact_sha256: {artifact_name: sha256}          # onboarding artifacts; part of the repo asset version
```

### 4.2 Unit (family-agnostic envelope)
```
Unit:
  schema_version: int
  unit_id: str
  repo_id: str; repo_asset_version: str
  family: str; family_version: str
  kind: str                         # family-defined, e.g. "bug"
  locus: {file: str, qualname: str, line_start: int, line_end: int}   # where it lives; used for exclusivity
  exclusivity_keys: [str]           # units sharing a key cannot co-occur (bugfix: function qualname)
  observability: "visible"|"hidden"|"n/a"
  evidence: {...}                   # family-defined (killing tests, doc quote, …)
  features: {str: float|str|bool}   # inputs to the difficulty prior (06)
  source: "ast_mutation"|"llm_authored"|"history_revert"|"imported"|...
  provenance: {generator: str, seed_path: str, llm_calls: [cache_key]}
  status: "candidate"|"validated"|"rejected"|"blacklisted"
  rejection_reasons: [str]
  review: {state: "none"|"pending"|"approved"|"rejected", reviewer: str?, note: str?}
```

### 4.3 VariantSpec
```
VariantSpec:
  variant_id: str                     # vs-...
  repo_id, repo_asset_version, family, family_version
  unit_ids: [str]                     # sorted
  knobs: {str: int|float|str|bool}    # validated against family.knob_schema()
  origin: {session_id?: str, proposal_seq?: int, export?: str, reason: str}
```

### 4.4 Task (catalog row)
```
Task:
  task_id: str; variant_id: str
  path: "tasks/<task_id>"
  materialized_at, builder_version
  gates: [{name, passed, details_ref, duration_s}]
  status: "valid"|"invalid"|"retired"
  units: [unit_id]; knobs: {...}
  reward_modes: ["binary","fraction","vector"]
  resources: {cpus, memory_mb, timeout_agent_s, timeout_verifier_s}
  instruction_sha256, verifier_sha256
```

### 4.5 TargetProfile (offline calibration)
```
TargetProfile:
  profile_id: str                     # e.g. "qwen3-14b@mini-swe-agent"
  agent: str                          # Harbor agent name, e.g. "mini-swe-agent", "claude-code"
  model: str; endpoint: str|null; provider: str
  limits: {max_steps: int, timeout_s: int, max_context_tokens: int|null}
  sampling: {…} | null                # provider-dependent; some APIs reject temperature/top_p (e.g. Anthropic API from 2026-10-21) — only send what the provider accepts
  pricing: {input_per_mtok: float, output_per_mtok: float, cache_read_per_mtok: float|null, tiers: [...]}  # for dry-runs
```

### 4.6 RolloutResult (what `report()` receives)
```
RolloutResult:
  task_id: str
  policy_version: str
  rollout_id: str                      # caller-unique
  group_id: str | null                 # GRPO group (rollouts sharing a prompt at one step)
  reward: float | null                 # as computed by the verifier for the configured mode
  units: [{unit_id, outcome: "solved"|"unsolved"|"error"}]   # from units.json
  regressions: int
  infra_error: bool; infra_error_kind: InfraErrorKind | null # D-18: excluded from learning
  usage: {steps: int|null, input_tokens: int|null, output_tokens: int|null, wall_s: float|null, cost_usd: float|null}
  is_eval_only: bool                   # true for held-out probes (not used for gradient)
  trajectory_ref: str | null           # optional pointer: trajectories/<owner_id>/<rollout_id>.json or an external URI
  timestamp: datetime; worker_id: str | null
```

`InfraErrorKind` [DECIDED, Phase 1] is a fixed vocabulary shared by sandbox backends (`ExecResult.infra_error`),
runners, verifiers (`units.json`) and rollout results, so infra failures can be counted and compared across backends
(`envloom.schemas._base.InfraErrorKind`):

| Kind | Meaning |
|---|---|
| `image_build` | An image could not be built |
| `image_pull` | A pre-built image could not be pulled |
| `sandbox_start` | A sandbox/container could not be started (or files could not be copied in) |
| `sandbox_lost` | A running sandbox disappeared (crashed, evicted, lifetime expired) |
| `agent_timeout` | The runtime stopped the agent for infrastructure reasons (agent-caused timeouts are scored, not infra) |
| `verifier_timeout` | The verifier exceeded its timeout while resource-starved |
| `verifier_crash` | The verifier crashed outside agent code, or wrote invalid output |
| `missing_output` | Expected output (reward files, junit, runner results) is missing |
| `resource_exhausted` | Out of memory, disk or process limits |
| `network` | Network failure between envloom/the runtime and the sandbox |
| `provider_error` | The container or inference provider returned an error |
| `other` | Anything else (the detail goes to logs/`infra_detail`) |

### 4.7 Event log record (JSONL)
```
{ "seq": int, "ts": iso8601, "worker": str|null, "session_id": str|null, "type": <type>, "payload": {...},
  "schema_version": int }
types:
  session_started {config_hash, seed, tool_version, name?, resumed}
  policy_advanced {policy_version, train_steps_since_prev, metadata}
  proposal {request_id, n, candidates: [...scored, truncated to top-K + sampled], selected: [variant_id], rng_path,
            eval_probes: [variant_id]}
  materialized {variant_id, task_id, gates_summary, duration_s, spec?}   # sessions log the spec
  materialize_failed {variant_id, failed_gates}
  rollout {RolloutResult}
  rollouts_reported {results: [RolloutResult], duplicates: [rollout_id]}  # one per Session.report call
  batch_delivered {request_id, requested, tasks: [{task_id, variant_id, group_size, substituted_for?}],
                   status: "full"|"partial"|"empty"}                     # what next_batch handed out
  session_state_changed {state: "active"|"paused"|"stopped", reason}
  budget_exhausted {budget: "max_rollouts"|"max_cost_usd", limit, used}
  teacher_settings_changed {teacher: {...complete settings}, changed: [key]}
  model_updated {kind: "online"|"refit", metrics}
  holdout_probe_requested {task_ids}
  exploration_adjusted {old_weights, new_weights, reason}
  snapshot {seq, path}
  note {text}
  job_progress {job_id, name, status, done, total, message}            # docs/17 §2.3
  gate_result {variant_id?, task_id?, family?, result: GateResult}      # docs/11 §1
  llm_cost {provider, model, family?, role, tier, cache_key, from_cache,
            input_tokens, output_tokens, cache_read_tokens, cost_usd, total_cost_usd, budget_usd}  # docs/10 §3
```
Event logs MUST be sufficient to reproduce every teacher decision given the same config and seed
([09](09-reproducibility-and-caching.md)).

### 4.8 Packet manifest (`manifest.jsonl`, one line per task)
```
{task_id, variant_id, repo_id, family, unit_ids, knobs, split: "train"|"val"|"test",
 license_spdx, difficulty: {profile_or_policy: {p_mean, p_ci90: [lo, hi], n_obs}},
 siblings: {knob_or_unit_move: [task_id|variant_id]}, tags: {...}, cluster_id}
```
plus `packet.json` (spec, lockfile hash, tool version, model snapshot reference), `model/` (difficulty model
parameters), `graph.json` (variant graph), `reports/`, `datacard.md`, `LICENSES/`.

## 5. Catalog (SQLite) tables [DEFAULT]

`repos`, `units`, `variants`, `tasks`, `gate_results`, `sessions`, `observations` (denormalized rollout outcomes
for fast model fitting: session, policy_version, task_id, unit_id, outcome), `exports`, `export_members`,
`reviews`, `llm_calls` (index into cache). Phase 1 ships `repos`, `units`, `tasks`, `rollouts` and
`observations` (migration `0001`); Phase 3 adds `sessions` (identity, unique name, single-writer lease;
migration `0002`); the others arrive with the streams that need them, each as a new Alembic revision. The catalog is an **index**; source-of-truth files on disk
(profiles, units.jsonl, events.jsonl) MUST be sufficient to rebuild it (`envloom catalog rebuild`).
