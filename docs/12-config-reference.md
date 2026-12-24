# 12 — Configuration reference

Configuration is YAML validated by pydantic models in `envloom.config`. Precedence: built-in defaults < workspace
`envloom.yaml` < preset < session/command file < CLI flags. The **effective** config is frozen into each session
(`sessions/<id>/config.yaml`) and hashed into the `session_started` event. All values below are [DEFAULT] unless a
decision is cited.

```yaml
schema_version: 1
seed: 1337                                 # D-10

workspace:
  path: ./ws                               # local path or URL, e.g. s3://bucket/prefix (D-25)
backends:                                  # all pluggable (docs/17 §2); entry-point names or import paths
  storage:
    kind: local                            # local | s3 | any fsspec protocol | <plugin>
    options: {}                            # e.g. {endpoint_url: "https://…", region: auto}; no credentials
  catalog:
    url: sqlite:///{workspace}/catalog.sqlite   # or postgresql://user@host/db (no password in the URL)
    db_schema: null                        # database schema of this workspace's tables (not on SQLite)
    table_prefix: ""                       # e.g. ws_a_: prefix of every table/index (docs/17 §2.2, E-03)
  sandbox:
    kind: harbor                           # harbor | <plugin>
    options: {env: docker}                 # Harbor environment provider
  executor:
    kind: inprocess                        # inprocess | <plugin>
    options: {max_workers: 8}
  sinks:                                   # JSONL session log is always on in addition to these
    - {kind: callback}                     # callback | jsonl | otel | <plugin>
    # - {kind: callback, options: {target: "pkg.module:fn", types: [job_progress]}}
    # - {kind: jsonl, options: {path: /var/log/envloom/events.jsonl}}
resources:
  max_parallel_containers: 8
  max_parallel_cpu_jobs: 8
  local_cache_dir: ~/.cache/envloom        # local working set for storage-backed workspaces
  local_cache_max_gb: 50
goal: general                              # bug_fixing | test_writing | codebase_specialization | general (D-32)
harbor:
  version: "0.27.0"                        # pinned by spike S1 (docs/spikes/S1-harbor.md)

onboarding:
  auto_accept: false
  flaky_reruns: 5
  split: {visible_ratio: 0.5, stratify_by: module}
  thresholds:
    clean_pass_rate: 0.99
    max_flaky_fraction: 0.05
    max_suite_runtime_s: 600
    max_hidden_runtime_s: 180
    min_tests: 300
    min_line_coverage: 0.70
    min_api_doc_coverage: 0.40
    loc_range: [2000, 60000]
  rename: {enabled: true, namespace_prefix: "acme_"}      # D-24
  llm_env_helper: {enabled: true}                         # Tier 1
  holdout_fraction: 0.2                                    # D-09

llm:                                        # see 10-llm-usage-tiers.md
  cache: {mode: record}
  budget_usd: 10
  providers:                                # api: openai | anthropic (inferred if omitted)
    openrouter: {base_url: "https://openrouter.ai/api/v1", api_key_env: OPENROUTER_API_KEY,
                 timeout_s: 120, max_retries: 2}
    anthropic: {api_key_env: ANTHROPIC_API_KEY}
  defaults: {provider: openrouter, model: anthropic/claude-haiku-5.5, max_tokens: 4096}
  pricing: {}                               # {model_id: {input_per_mtok, output_per_mtok, cache_read_per_mtok}}
                                            # used when the provider reports no cost (OpenRouter does)

families:                                   # full defaults: `envloom families config <name>`
  bugfix:
    enabled: true
    sources: {ast_mutation: true, llm_authored: false, history_revert: false}
    operators: [cmp_swap, bool_swap, off_by_one, const_change, negate_cond, drop_branch, drop_stmt,
                swap_args, exc_change, wrong_return, iter_change, fmt_change]
    allow_ungrounded_hidden: false          # D-17
    naturalize: {enabled: true, keep_raw_on_fail: false}
    assets: {max_candidates_per_function: 6, max_units_per_function: 3, max_functions: null,
             qualnames: null, decoys: true, batch_timeout_s: 600,
             build_per_test_timeout_s: null, build_timeout_factor: 5.0, build_timeout_min_s: 10,
             min_api_doc_coverage: 0.2}   # null: derived from the clean baseline run
    interaction: {check: true, on_masked: drop}   # masked-unit check at materialization (05 §2)
    constraints: {min_units: 1, max_units: 60, max_hidden_fraction: 1.0, require_visible: 0}
    knobs:
      stated_count: [false, true]
      hint_level: [0, 1, 2, 3]
      decoys: [0, 1, 2]
    reward: {default_mode: binary, fraction_regression_penalty: 0.0, infra_error_reward: 0}
    size_presets: {XS: 1, S: 3, M: 6, L: 12, XL: 20, XXL: 30, XXXL: 40}
    environment: {base_image: null, pip_install: []}
    verifier: {per_test_timeout_s: 60, total_timeout_s: 1200, cpus: 2, memory_mb: 4096}
    agent: {timeout_s: 10800, cpus: 2, memory_mb: 4096, storage_mb: 10240,
            network_mode: public, allowed_hosts: []}
    llm: {...}                              # per-role toggles, 10 §2; grounding_judges and
                                            # naturalize are on by default and need an API key
  testwrite:                                # docs/18
    enabled: true
    operators: [...]                        # same twelve operators as bugfix
    max_mutants_per_function: 5
    min_units: 1
    max_units: 200
    knobs: {scope: [function, class, module], visibility: [white_box, black_box],
            existing_tests: [none, partial, full_minus_scope], hint_level: [0, 1, 2]}
    pass_threshold: 0.8
    default_mode: fraction
    output_dir: tests/generated
    build_batch_size: 50
    build_test_timeout_s: 300
    build_per_test_timeout_s: null   # null: max(10 s, 5 x clean run of the covering tests), capped
    build_workers: 4                 # validation containers at once
    max_functions: null              # cap candidate functions per repo (deterministic sample)
    verifier: {per_test_timeout_s: 60, total_timeout_s: 1200, min_mutant_timeout_s: 10,
               fast_clean_run_s: 20, max_workers: 4, cpus: 2, memory_mb: 4096}
    agent: {timeout_s: 10800, cpus: 2, memory_mb: 4096, storage_mb: 10240}
  reconstruct:                              # docs/19
    enabled: true
    include_dunders: false
    knobs: {keep_docstring: [true, false], keep_tests_visible: [all, partial, none],
            stub_style: [raise, pass, delete], hint_level: [0, 1, 2]}
    constraints: {min_units: 1, max_units: 20, min_body_statements: 3, max_per_module: null}
    reward: {default_mode: binary, infra_error_reward: 0}
    build_batch_size: 50
    build_test_timeout_s: 300
    build_per_test_timeout_s: null   # null: max(10 s, 5 x clean run of the covering tests), capped
    build_workers: 4                 # validation containers at once
    max_functions: null              # cap candidate functions per repo (deterministic sample)
    verifier: {per_test_timeout_s: 60, total_timeout_s: 1200, cpus: 2, memory_mb: 4096}
    agent: {timeout_s: 10800, cpus: 2, memory_mb: 4096, storage_mb: 10240}
  detect: {enabled: false}                  # test-only in v1
  imported: {enabled: true}
  synthetic: {enabled: true, world: null}   # envloom.sim only; set by create_synthetic_workspace (13 §E1)

difficulty:                                 # 06
  model: irt_v1
  load_fn: log
  priors: {theta0_sd: 1.5, tau_per_1k_steps: 1.0, b_sd: 1.0, repo_sd: 0.7, task_sd: 0.3, rollout_sd: 1.0}
  quadrature_nodes: 8                       # E1: no loss vs 16, half the refit time
  refit_every_unit_obs: 2000
  max_ece: 0.10
  beta_fallback: {discount: 0.9}
  skill_groups: []                          # [LATER] multi-skill offsets

teacher:                                    # 07
  band: [0.25, 0.75]
  group_size: 8
  objective: mixed_group                    # mixed_group | variance
  info_bonus: 0.2
  cost_weight: 0.0
  candidates_per_slot: 20
  novelty: {reuse: 1.0, new_variant: 1.3, new_repo: 1.6, unit_novelty: true}
  caps: {max_task_reuse: 4, max_repo_share: 0.25, window: 512, explore_floor: 0.10}
  families_mix: null                        # null = derive from `goal` + repo eligibility; or e.g. {bugfix: 0.5, testwrite: 0.5}
  holdout: {every_steps: 200, probes: 16, gap_tolerance_per_1k: 0.15, explore_gain: 0.25,
            min_repos_for_repo_holdout: 5}  # fewer repos: hold out modules / unit subsets (D-33)
  prefetch: {per_repo: 4, lookahead_steps: 100, max_wait_s: 0}
  diversity: {same_repo: 0.3, same_module: 0.2, unit_overlap: 0.5}

session:                                    # 08 §1.1, 09 §6.1
  snapshot_every: 500                       # events between snapshots (also on advance/close)
  lease_ttl_s: 60                           # single-writer lease; heartbeat every ttl/3 (E-06)
  budgets: {max_rollouts: null, max_cost_usd: null}   # stop proposing when reached (E-08)
  http: {host: 127.0.0.1, port: 8765, token_env: ENVLOOM_TOKEN}

runner:                                     # rollout runner (08 §5) [DEFAULT, Phase 3]
  harness: builtin                          # builtin (envloom-bash agent on any SandboxBackend) | harbor
  max_concurrency: 4                        # rollouts at once (<= resources.max_parallel_containers)
  max_steps: 50                             # when the profile sets no limits.max_steps
  command_timeout_s: 180                    # per agent command
  max_observation_chars: 10000              # command output shown per step (head + tail)
  max_format_errors: 3                      # consecutive replies without exactly one bash block
  max_tokens_per_step: 4096                 # max_tokens per model call (lowered near the context cap)

calibration:                                # ws.calibrate / envloom calibrate defaults (08 §5.4)
  n_tasks: 24
  rollouts_per_task: 4                      # small groups keep calibration cheap (13 §2)
  sizes: [1, 2, 4]                          # units per task, cycled over the anchors of each repo/family
  families: null                            # null: every enabled family eligible for each repo
  budget_usd: null                          # null: the caller must pass budget_usd

review: {sample_rate: 0.02}
export: {max_tasks_per_unit: 3, cluster_jaccard: 0.8}
logging: {level: INFO, wandb: {enabled: false}, mlflow: {enabled: false}}
```

Notes [DEFAULT]: `workspace.path` is not written into the stored `envloom.yaml`; the location given to
`Workspace.init/open` wins. Configuration never holds secrets, because it is stored: credential-like
`backends.storage.options` (`key`, `secret`, `token`, …) and catalog URLs with a password are refused. Pass them
per workspace with `Workspace.init/open(..., credentials=WorkspaceCredentials(storage_options={...},
catalog_options={"password": ...}))`, or let the libraries find them (AWS credential chain, `PGPASSWORD`); see
[17 §2.5](17-extensibility-and-embedding.md). Several workspaces can share one database by giving each its own
`backends.catalog.table_prefix` (lower-case identifier, ≤ 24 characters) and/or `db_schema`. When `backends.storage.kind` is the default `local` and the location is a URL
(`s3://…`), the kind is taken from the URL scheme. LLM roles are enabled per family under
`families.<name>.llm.<role>: {enabled: bool, tier: 1|2|3 (optional)}`; family-independent roles are the
`onboarding.llm_*` toggles. A call is refused unless its role is enabled and, if a `tier` is given, called at that
tier. `llm.budget_usd` caps the spend of one client (one command); the pre-call check reserves the worst case
(prompt estimate + `max_tokens`), so `0` allows replay only. It covers build-time LLM use only: rollouts of a
target profile are budgeted per run (`budget_usd` of `calibrate`/`tasks run`, [08 §5](08-api-and-integrations.md#runner)).
A target profile's `provider` names an `llm.providers` entry (its `base_url` and `api_key_env`); the profile's
`endpoint` overrides the `base_url`. A profile whose provider is not configured must set `endpoint` and is used
without a key (e.g. a local inference server). Keys can also be passed per workspace with
`WorkspaceCredentials(inference_api_keys={"<provider>": key})`.

## Presets <a id="presets"></a>

| Preset | Purpose | Key overrides |
|---|---|---|
| `grpo-g8` | Online GRPO with groups of 8 | `band [0.25,0.75]`, `group_size 8`, `objective mixed_group` |
| `grpo-g16` | Larger groups | `group_size 16`, `band [0.15,0.85]` |
| `frontier-eval` | Offline: hard-but-valid eval tasks (e.g. pass@3 = 0 for a profile) | objective `frontier_eval`, `k: 3`, upper bound on pass rate 0.05 |
| `sft-harvest` | Offline: collect successful trajectories from a strong profile | objective `sft_harvest`, band `[0.3, 0.9]`, keep trajectories |
| `llm-heavy` | More LLM use at build time | Tier 2 authored units, instruction variants, probe feature |
| `tier0` | No LLM anywhere | all LLM roles off; hidden-only units disabled |

## Target profile file (`profiles/*.yaml`)

```yaml
profile_id: qwen3-14b@mini-swe-agent
agent: mini-swe-agent                       # harness name; `envloom-bash` for the built-in runner
model: qwen/qwen3-14b                       # provider slug (verify)
provider: openrouter
endpoint: https://openrouter.ai/api/v1
limits: {max_steps: 100, timeout_s: 3600, max_context_tokens: 32768}   # enforced by the runner (08 §5.2)
sampling: null
pricing: {input_per_mtok: null, output_per_mtok: null}   # fill after Q-04
```
