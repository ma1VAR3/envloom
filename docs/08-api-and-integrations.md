# 08 — API, CLI and integrations

Design rule ([D-19](00-vision-and-decisions.md#d-19)): **library first**. Everything the CLI does is a Python call;
the HTTP service is a thin wrapper. Signatures below are [DEFAULT] for Phase 0 stubs; names of public classes and
methods are [DECIDED] unless an integration spike forces a change.

## 1. Python API

```python
from envloom import Workspace, TargetProfile, RolloutResult

ws = Workspace.init("./ws")  # or Workspace.open("./ws")
# Embedders pass backends explicitly (all optional; defaults are local), see docs/17 §2:
# ws = Workspace.open("s3://bucket/ws", catalog="postgresql://…", sandbox=my_backend,
#                     executor=my_executor, sinks=[my_sink])

# --- offline, model-independent ---
job = ws.onboard(
    ["git+https://github.com/pyparsing/pyparsing@3.3.3", "pypi:Markdown==3.11.2"], parallel=4
)  # JobHandle; visibility= is required for git, local and archive refs (D-31)
print(job.wait())  # {"repo_ids": [...], "failed": {ref: reason}}
print(ws.reports.onboarding())  # multi-repo summary (markdown/json)
ws.accept(["r-pyparsing-…"])
ws.reject(["r-…"])
ws.set_holdout(["r-…"])
job = ws.build_assets(families=["bugfix", "testwrite", "reconstruct"])  # JobHandle (D-28)
job.wait()  # {"pools": [AssetPoolSummary...], "skipped": [...]}; or poll / stream / cancel
ws.eligibility("r-pyparsing-…")  # {family: (eligible, reason)}

# --- inspect tasks before any model exists (Phase 1) ---
specs = ws.sample_specs("bugfix", "r-pyparsing-…", n=5)  # random valid specs, default knobs
task = ws.materialize(specs[0])  # tasks/<task_id>/ in storage + catalog record + gate events

# --- batch generation: N calibrated environments for a fixed model, no session (D-34) ---
gen = ws.generate(
    TargetProfile.load("profiles/qwen3.8-27b.yaml"),
    200,
    band=(0.25, 0.75),
    goal="codebase_specialization",
    budget_usd=25,
)  # JobHandle (§1.2)
result = GenerateResult.model_validate(gen.wait())  # tasks with difficulty estimates
ws.estimate_cost("calibrate", profile=prof, n_tasks=24, rollouts_per_task=4)  # cost + time (11 §4)
ws.estimate_cost("session", n_tasks=500)  # materialization time of a planned session

# --- online session (attached to a training run) ---
sess = ws.session(
    name="grpo-qwen14b-01", config="presets/grpo-g8.yaml", seed=7, policy_version="step-0"
)  # creates or resumes (same name ⇒ resume)
source = sess.task_source()  # TaskSource

batch = source.next_batch(32)  # list[TaskHandle]; each has .task_id, .path (Harbor dir),
#   .group_size, .is_eval_only, .metadata
# ... trainer runs rollouts on its own infrastructure ...
sess.report(
    [
        RolloutResult(
            task_id=...,
            policy_version="step-0",
            units=[...],
            regressions=0,
            infra_error=False,
            reward=1.0,
            rollout_id=...,
            group_id=...,
        )
    ]
)
sess.advance("step-50", train_steps=50)  # new checkpoint
sess.predict(task_or_spec, policy_version=None)  # -> {p_mean, p_ci90, n_obs}
sess.siblings(task_id, move="easier")  # variant graph navigation
sess.snapshot()
sess.close()

# --- offline calibration & export ---
prof = load_target_profile(Path("profiles/qwen3-14b.yaml"))  # envloom.reports.load_target_profile
job = ws.calibrate(prof, n_tasks=24, rollouts_per_task=4, budget_usd=20)  # JobHandle (§5)
result = job.wait()  # CalibrationResult as JSON: status, theta_mean/sd, cost, per-task summary
ws.calibrated_ability(prof.profile_id).prior()  # (mean, sd): cold-start prior (07 §9)
ws.run_task("t-…", prof, n=2)  # spot-check rollouts on one task -> list[RolloutResult]
ws.export(spec="exports/eval-v1.yaml")  # -> packet dir (immutable)
ws.import_tasks("path/or/hf-dataset")  # imported family
```

`TaskSource` is also a plain Python iterator (`for handle in source:` yields single tasks with the configured group
size) and exposes `as_torch_dataset()` (an `IterableDataset`) for trainers that expect datasets [LATER].

### 1.1 Sessions as built (Phase 3) [DEFAULT]

```python
sess = ws.session(
    "grpo-01",
    policy_version="step-0",
    teacher=factory,  # create or resume (same name)
    config={"teacher": {...}, "session": {"budgets": {"max_rollouts": 100_000}}},
)
batch = sess.task_source().next_batch(32, timeout=0)  # TaskBatch (a list) with .status
batch.status  # "full" | "partial" | "empty" | "paused" | "stopped" | "exhausted"
sess.report(results)  # RolloutResult list; may be from older policy versions
sess.advance("step-50", train_steps=50)
sess.holdout_tasks()  # eval-only probes (docs/07 §5); report with is_eval_only=True
sess.status()  # SessionStatus, schema in schemas/session_status.schema.json
sess.pause()
sess.resume()
sess.stop()
sess.update_settings({"band": [0.2, 0.8], "group_size": 16})  # logged event (E-10)
sess.predict(task_id_or_spec)
sess.siblings(task_id, "easier")
sess.snapshot()
sess.close()
ws.replay_session("grpo-01", teacher=factory)  # recompute every decision from the log
```

- **Creation and resume.** `ws.session(name, ...)` creates the session if the name is new (then
  `policy_version` is required) and resumes it otherwise, from storage alone: the latest snapshot plus the log
  tail ([09 §6](09-reproducibility-and-caching.md#resumability)). `config` (a YAML path or a mapping merged over
  the workspace config) and `seed` are frozen at creation; on resume they must be omitted or equal. A different
  `policy_version` on resume is recorded as an `advance` with zero steps. The default seed is derived from the
  workspace seed and the session name, so two sessions with the same seed and inputs decide identically.
- **Teacher.** `teacher=` is a factory `(TeacherContext, TeacherConfig, seed) -> Teacher` (contract in
  `envloom.teacher.base`; `seed` is derived from the session seed); the default is
  `envloom.teacher.make_teacher`, the bandit teacher of [07](07-teacher-sampler.md). Pass the same factory on
  resume and replay. The session builds the workspace-backed
  `TeacherContext`; the teacher's view (training/holdout repos, eligible families per repo, goal, initial
  archive) is frozen at creation in `sessions/<id>/context.json`, so later repo or asset changes do not alter a
  running session. The family mix is resolved from `teacher.families_mix` or the goal on every call, so it
  follows settings changes.
- **`next_batch(n, timeout=None)`** asks the teacher for `n` tasks and delivers them. Selected specs that are
  not built are materialized in the background through the workspace's `JobExecutor`; the call waits up to
  `timeout` seconds (default `teacher.prefetch.max_wait_s`, 0 = never), then substitutes each missing task
  with the best built candidate (highest teacher score, then the ready buffer, then the archive) and keeps
  building the original for later. `TaskBatch.status == "empty"` (and the `batch_delivered` event) is the
  explicit "buffer empty" signal (E-09). When paused, stopped or out of budget the batch is empty with that
  status and nothing is proposed. Prefetch workers keep `teacher.prefetch.per_repo` ready tasks per training
  repo x family, using `Teacher.prefetch_targets`.
- **`TaskHandle`**: `task_id`, `path` (local Harbor directory; for object stores the working-set copy),
  `ref` (storage key `tasks/<task_id>`), `group_size`, `is_eval_only`, `metadata` (`variant_id`, `repo_id`,
  `family`, `unit_ids`, `policy_version`, `session_id`, `request_id`, `substituted_for` if substituted).
- **`report(results)`**: the difficulty model learns first, then `Teacher.observe` sees the usable results.
  Eval-only probe results go to the teacher (its overfitting detector compares them with predictions that
  know nothing about held-out repos) but not to the difficulty model
  (`envloom.session.engine.LEARN_FROM_EVAL_ONLY = False` [DEFAULT]; reason in [06 §2.4](06-difficulty-model.md)).
  Rollouts with `infra_error` are counted but never learned from (D-18); a result is attributed to its own
  `policy_version`, however late it arrives (D-19); an already reported `rollout_id` is ignored and counted as
  a duplicate; an unknown task ID fails the whole call without recording anything. `trajectory_ref` must be
  `None`, an external URI (`scheme://...`, passed through) or `trajectories/<session_id>/<rollout_id>.json`
  in workspace storage (E-11, `envloom.schemas.trajectory_key`). Verifier `signals` travel with each result
  into the `rollouts_reported` event (E-12). Results are also indexed in the catalog.
- **Budgets** (`session.budgets.max_rollouts`, `max_cost_usd`, counted over every reported rollout and
  `usage.cost_usd`): when one is reached the session logs `budget_exhausted` and stops proposing; reports are
  still accepted (E-08). `pause()`/`resume()` toggle proposing; `stop()` is final. [DEFAULT] The session counts
  cost only from reported `usage.cost_usd`; it does not subscribe to `llm_cost` events (those describe the
  runner's own calls and envloom's build-time LLM use, and a trainer's rollouts never produce them). A trainer
  that wants cost budgets fills `usage.cost_usd`; envloom's runner does.
- **Options when opening.** `ws.session(name, ..., ability_prior=(mean, sd))` starts the first policy
  version's chain from a known ability (a calibration's `result.prior()`); it is logged in the first
  `policy_advanced` event's metadata, so replay sees it. `background=False` runs prefetch inline instead of in
  job threads (simple scripts and tests).
- **Built specs.** A family may drop masked units, so a task's spec can differ from the requested one; the
  `materialized` event carries the requested `variant_id` and the built `spec` (`spec_of_task`), and the model
  learns about the built spec.
- **Runner-driven sessions** (`envloom.session.driver`): `run_batch(session, runner, agent, n)` asks for `n`
  tasks, runs one group per task with any `Runner` (rollout IDs `<session_id>.<request_id>.<task_id>.<k>`,
  `owner_id` = session ID, so trajectories land under `trajectories/<session_id>/`) and reports the results
  with their cost; `run_probes` does the same for `holdout_tasks()`; `estimate_batch_cost` gives the runner's
  range for a batch. This is how envloom's runner acts as the trainer (batch generation, the Phase 3 exit
  test, E3).
- **Single writer.** A session holds a lease in the catalog (E-06, `session.lease_ttl_s`, renewed every third
  of it by a heartbeat thread). A second writer gets `SessionLeaseError` until the owner closes or its lease
  expires; a writer that lost its lease is fenced and cannot append. One session object serializes its calls
  (thread-safe); the HTTP service ([§3](#3-http-service-optional-envloomhttp)) wraps one.
- **`status()`** returns `SessionStatus` (versioned; E-07): ability of the current version with a 90%
  interval; predicted (before learning) versus observed mean reward overall and for the current version;
  completed groups and the zero-variance share; coverage (repos used, units seen, repo and family shares);
  holdout probes and the train/holdout residual gap; prefetch pending/ready/failed; counters; budgets; log
  position; lease; and `teacher`, the teacher's own `diagnostics()` (e.g. train/holdout ability and gap; omitted
  when empty). `ws.session_status(name)` (`envloom.session.peek_session_status`) computes the same status
  read-only from the latest snapshot and the log tail, without the lease, so it works while a trainer holds
  the session (`envloom session status`).
- **Teacher hooks.** Besides `propose`/`observe`/`advance`/`prefetch_targets`, the `Teacher` protocol has
  `substituted(selected, delivered)` (called while applying `batch_delivered`, live and on replay, for every
  substituted slot, so exposure state follows what was delivered), `drain_adjustments()` (called after every
  `propose`, `observe` and `advance`; each `ExplorationAdjustedPayload` is logged as `exploration_adjusted`)
  and `diagnostics()` (JSON for `status().teacher`). `envloom.teacher.TeacherHooks` gives trivial defaults.
  Materialized held-out probe tasks appear in `TeacherContext.archive()` so the teacher can look its probes up;
  the session never delivers them in training batches. Context units leave out knob-driven kinds
  (`envloom.families.base.KNOB_DRIVEN_KINDS`).
- **Events.** Every session event carries `session_id` and the log's own `seq`, and is delivered to the
  workspace's sinks (`ws.subscribe`). `model_updated` events of a session's model are derived and go to the
  workspace bus only (workspace sequence numbers).

**Asynchrony:** trainers may report results from older policy versions after `advance`; every result carries its
`policy_version`, and the model attributes it correctly. `next_batch` never blocks on materialization unless asked
to (`timeout`); missing tasks are substituted by ready ones (§1.1).

**Thread/process safety:** one `Session` object owns state. Multiple trainer workers call it via the HTTP service or
write per-worker event logs that the session merges ([01 §6](01-architecture.md#6-concurrency-and-process-model)).

[DEFAULT] `ws.calibrate(profile, *, preset=None, n_tasks=None, rollouts_per_task=None, budget_usd=None,
sizes=None, families=None, repo_ids=None, design=None, run_id=None, force=False)`: missing values come from the
`calibration` config section ([12](12-config-reference.md)); a budget is required (argument or
`calibration.budget_usd`). It refuses to start (`BudgetExceededError`) when the plan's upper estimate exceeds the
budget or the profile's prices are unknown, unless `force=True`. `design` is any `CalibrationDesign`
(`select(ws, plan) -> list[VariantSpec]`); the default `AnchorDesign` spreads anchors round-robin over (accepted
repo, eligible family) pairs and cycles `sizes` units per task, deterministically from the workspace seed. A
teacher-backed design plugs in there: `TeacherDesign` serves the presets `frontier_eval` and `sft_harvest`
(`default_design(preset)` picks the design for a preset). Passing an earlier `run_id` resumes that run
(rollouts already in the catalog are skipped).

### 1.2 Batch generation as built (Phase 3) [DEFAULT]

`ws.generate(profile, n, *, band=None, goal=None, families=None, budget_usd=None, rollouts_per_task=None,
batch_size=None, max_rounds=None, margin=0.1, teacher=None, run_id=None, force=False) -> JobHandle` builds `n`
tasks whose pass rate for `profile` is confidently inside `band` (default `teacher.band`). It runs a session
named `generate-<run_id>` (run IDs `g-<ULID>`) under policy version `profile:<profile_id>` (the calibration
chain, starting from `ws.calibrated_ability()` when one exists), driven by the workspace's runner through
`run_batch`: each round proposes `batch_size` tasks (default 8), runs `rollouts_per_task` rollouts each
(default `teacher.group_size`) and reports them. The session gets the band, `group_size`, no holdout probes,
no background prefetch, the goal's family mix and `max_cost_usd = budget_usd`.

- **Confidently in the band:** a built task whose 90% predicted interval lies inside
  `[band_lo - margin, band_hi + margin]`, ranked by distance of the predicted mean to the band center.
- **Stops** with status `completed` (`n` such tasks), `budget_exhausted` (session budget reached, or the runner's
  upper estimate of the next round does not fit what is left), `max_rounds`, `no_tasks` (two empty rounds) or
  `cancelled`.
- **Budget:** required. Before starting, `estimate_workspace_cost("generate")` must fit unless `force=True`
  (unknown prices are refused without `force`); during the run, spend is the reported `usage.cost_usd`.
- **Files:** `generations/<run_id>/plan.json` (`GeneratePlan`) and `result.json` (`GenerateResult`: status,
  tasks with predicted mean and interval, observed rollouts and mean reward, rounds, rollouts, cost, the
  profile's ability). Passing `run_id` resumes from the stored plan and the session's log.
- CLI: `envloom generate --profile P.yaml -n N --budget-usd X [--band LO HI] [--goal G] [--family F ...]
  [--rollouts K] [--batch-size B] [--margin M] [--run-id ID] [--force]` (blocks, prints the result JSON).

`ws.estimate_cost(plan="calibrate"|"generate"|"session"|"assets", *, profile=None, n_tasks=None,
rollouts_per_task=None, n_units=0, families=None, budget_usd=None) -> CostEstimate` returns cost **and time**
(sandbox-hours and wall-clock hours at the configured parallelism) for a planned operation, using the workspace's
measured rollouts and build times when there are enough ([11 §4.2](11-quality-and-reports.md#cost-dry-run)).

`envloom.introspect.describe(config=None, families=None)` returns machine-readable descriptions of goals,
families (knobs with directions and allowed values, settings) and every config key: title, help, type, choices,
bounds, default, JSON Schema and, given a workspace config, the effective value (E-15). Everything is derived
from the pydantic models (`Field` metadata, attribute docstrings, the comment above a field), so it cannot drift
from what envloom accepts.

Long-running methods (`onboard`, `build_assets`, `generate`, `calibrate`, `export`) return a `JobHandle`
([17 §2.3](17-extensibility-and-embedding.md)). Every event is also published to the configured event sinks
([17 §2.4](17-extensibility-and-embedding.md)).

## 2. CLI <a id="cli"></a>

Commands marked ✓ exist today; the rest land with their phase. Every command takes `-w/--workspace`
(default `.`) where it needs one.

```
✓ envloom init <ws> [--config envloom.yaml]
✓ envloom onboard <ref...> [--file repos.txt] [--visibility public|private] [--parallel N]
✓ envloom repos [list|show <repo>|accept <repo...>|reject <repo...>|holdout <repo...>|curated]
✓ envloom assets build [--family bugfix ...] [--repo ...]
✓ envloom tasks [sample --family F --repo R -n N [--units K]|materialize <specs.json[l]>|show <task>]
✓ envloom tasks run <task> (--profile <yaml> | --agent oracle|nop) [-n N] [--budget-usd X] [--force]
  envloom tasks [list|validate <task>]
✓ envloom families [list|config <name> [--schema] [-w ws]]
✓ envloom catalog migrate          envloom catalog rebuild
✓ envloom report [onboarding|assets|workspace|tasks] [files... | -w ws] [--json] [--out dir]
  envloom report [session <name>|export <packet>|datacard <packet>]
✓ envloom cost estimate [--profile ...] [--tasks N --rollouts K] [--units N --family F] [--budget X]
✓ envloom cost estimate --plan calibrate|generate|session|assets -w ws [--profile ...] [...]   # + time
✓ envloom describe [goals|families|knobs|config] [--family F] [-w ws] [--schema]   # JSON (E-15)
✓ envloom schemas export <dir>     envloom version
✓ envloom session start --name N [--policy-version V] [--config YAML] [--seed S]   # create or resume
✓ envloom session [status|pause|resume|stop|replay [--until-seq N]] --name N       envloom session list
  envloom session [report-file <results.jsonl>|advance <version>] --name ...
✓ envloom serve --session <name> ... [--policy-version V] [--host --port] [--no-auth]   # HTTP service
✓ envloom calibrate --profile <yaml> [--budget-usd X] [--preset P] [--tasks N] [--rollouts K]
                    [--family F ...] [--repo R ...] [--run-id ID] [--force]
✓ envloom calibrations [--profile-id ID]                 # finished runs as JSONL
✓ envloom generate --profile <yaml> -n N --budget-usd X [--band LO HI] [--goal G] [--family F ...] [...]
  envloom jobs [list|show <id>|cancel <id>]
  envloom export --spec <yaml>      envloom import <dir|hf-dataset>
  envloom review [queue|show|approve|reject] ...
✓ envloom replay --session <name> [--until-seq N]       # reproduce decisions from the event log
  envloom doctor                                        # environment checks (docker, harbor, disk, versions)
```

`envloom tasks sample` is a stand-in for the teacher: it draws random valid unit sets with default
knobs, deterministically from the workspace seed, so tasks can be built and inspected without a model.
`envloom onboard` exits with 1 if any reference failed and prints each failure's reason.

## 3. HTTP service (optional, `envloom[http]`)

`envloom serve` exposes (JSON, pydantic schemas published as OpenAPI):
- `POST /v1/sessions/{name}/propose {n}` → task handles (with a download URL or shared-filesystem path)
- `POST /v1/sessions/{name}/report [RolloutResult]`
- `POST /v1/sessions/{name}/advance {policy_version, train_steps}`
- `GET  /v1/sessions/{name}/status`, `GET /v1/tasks/{task_id}` (tarball), `GET /v1/predict?...`
Auth: static bearer token from config; bind to localhost by default.

**As built (Phase 3) [DEFAULT].** FastAPI + uvicorn (extra `envloom[http]`): the request and response bodies are
the existing pydantic models, so OpenAPI (`/openapi.json`, `/docs`) comes for free, and synchronous endpoints run
in a thread pool, which suits the thread-safe session object. `envloom.service.create_app(ws, sessions, *,
token)` builds the app over open sessions; `envloom serve --session NAME [--session ...]` opens them (creating
with `--policy-version` if needed), holds their leases and serves on `session.http.host`/`port` (default
`127.0.0.1:8765`). Endpoints: `GET /v1/health`; `POST /v1/sessions/{name}/propose {n, timeout}` →
`BatchOut` (request ID, batch status, tasks with server path, `ref` and `download_url`); `POST .../report
[RolloutResult]` → `{received, next_seq}`; `POST .../advance {policy_version, train_steps}` → `SessionStatus`;
`POST .../holdout` → the eval-only probes as `BatchOut`; `POST .../control {action: pause|resume|stop, reason}`
→ `SessionStatus`; `GET .../status` → `SessionStatus`; `GET /v1/tasks/{task_id}` → a deterministic
`tar.gz` of the task directory; `GET /v1/predict?session=&task_id=&policy_version=` → `Prediction`. The bearer
token is read from the environment variable named by `session.http.token_env` (default `ENVLOOM_TOKEN`) and
compared in constant time; without it `serve` refuses to start unless `--no-auth` is given on a loopback
address. Errors: unknown session or task 404, session state conflicts (stopped, lease) 409, other envloom
errors 400.

## 4. Trainer adapters <a id="adapters"></a>

Exact upstream APIs are verified in the Phase 0 integration spike ([Q-02](15-open-questions-and-risks.md)); the
intended shape:

| Trainer | Upstream hook (as of Nov 2026, verify) | Our adapter |
|---|---|---|
| **SkyRL** | `HarborGenerator` implements SkyRL's `GeneratorInterface` (Harbor runs agent + verifier) | `envloom.integrations.skyrl.EnvloomGenerator`: wraps `HarborGenerator`; pulls tasks from `TaskSource`, reports results (incl. `units.json`, `infra_error` masking) |
| **Prime Intellect verifiers / prime-rl** | `HarborTaskset` wraps a directory of Harbor tasks | `envloom.integrations.verifiers.EnvloomTaskset`: dynamic taskset backed by a session |
| **OpenEnv** (Meta/HF, Gymnasium-style `reset/step/state`, experimental) | Environment server | `envloom.integrations.openenv`: `reset()` pulls the next task; terminal step reports the result |
| **TRL** | Harbor integration for agentic tasks; GRPO trainer | dataset/iterator adapter + reward callback |
| **Tinker cookbook** | Harbor RL recipe | example recipe using `TaskSource` |
| **Anything else** | — | Python iterator + `report()`, or the HTTP service |

Adapters MUST: pass `group_size`; mark eval-only probes so they are not used for gradients; read `units.json`; set
`infra_error` and let the trainer mask those rollouts; tag results with the policy version the trainer used.

Target integration effort for users: **≤ 10 lines** changed in a supported trainer's config/script, shown in
examples under `examples/<trainer>/`.

## 5. Runner <a id="runner"></a>

Used for offline calibration, batch generation and spot checks (not for online training, whose rollouts the
trainer runs). Requirements: concurrency limits, per-run timeouts, step and context caps, budget enforcement
(stop when `budget_usd` would be exceeded by the next batch's estimate), infra-error classification (retry once
on infra errors, never count them as failures), per-rollout token and cost accounting, and a trajectory per
rollout ([17 §6](17-extensibility-and-embedding.md) E-11, E-13). Keys come only from the environment variable
named in `llm.providers.<provider>.api_key_env` or from `WorkspaceCredentials(inference_api_keys={provider:
key})`; they are never written to tasks, logs, events or trajectories.

### 5.1 Harness choice [DEFAULT, Phase 3]

Two `Runner` implementations ship; `runner.harness` selects one ([12](12-config-reference.md)):

- **`builtin` (default): `envloom.runner.agent.AgentRunner`**, envloom's own small agent on any
  `SandboxBackend`. Chosen as the default because embedders bring their own container runtime (D-27) and only
  implement `SandboxBackend`; Harbor's agents need Harbor's own environment providers. It also keeps the model
  call on the host (no key inside a sandbox), gives envloom the trajectory, token and cost data it needs (E-11,
  E-13), and makes every limit enforceable without patching third-party agents.
- **`harbor`: `envloom.runner.harbor.HarborRunner`**, Harbor's pre-integrated agents (`mini-swe-agent`,
  `claude-code`, …) through `harbor run` with `--model`/`--base-url` (spike S1). Kept for comparisons with
  published Harbor numbers and for agents envloom does not reimplement. It does not write envloom trajectories
  (its `trajectory_ref` is Harbor's local trial directory) and enforces budgets only between batches.

Calibrated abilities are per **profile** (model + harness): numbers from the two harnesses are not
interchangeable, so a profile's `agent` field should name the harness it was measured with (`envloom-bash` for
the built-in one).

### 5.2 The built-in harness [DEFAULT]

One rollout:
1. **Agent sandbox.** `start` the repository base image (`ctx.repo_image`) with the task's `cpus`/`memory_mb`
   and the **network off**, then `put` the agent's view of `/app` (emulated base tree + task overlay) and remove
   the overlay's deletions. This equals building `environment/Dockerfile`, without an image build per task.
2. **Agent loop** (harness `envloom-bash/1`). The transcript starts with a fixed system prompt and the task's
   `instruction.md`. Every reply must contain exactly one fenced `bash` block; the command runs as
   `bash -c <cmd>` in `/app` (a fresh shell per command) with `runner.command_timeout_s`, and the next user
   message is its exit code and output (head and tail kept within `runner.max_observation_chars`). The loop ends
   when the model replies `echo ENVLOOM_SUBMIT` (`submitted`), at `limits.max_steps` (else `runner.max_steps`),
   at the rollout timeout (`min(request, profile limits.timeout_s, task agent timeout)`), when the estimated
   prompt (characters / 4) leaves fewer than 256 tokens of `limits.max_context_tokens` (`context_limit`; each
   call's `max_tokens` is also lowered to fit), or after `runner.max_format_errors` consecutive replies without
   exactly one block. These endings are the agent's and are scored normally. Plain text actions (no native tool
   calling) work with every OpenAI-compatible endpoint; native tool calling is a later option.
3. **Verification.** The task's `artifacts` are copied out of the agent sandbox and graded by
   `envloom.gates.harness.run_task_verifier` in a **separate** verifier sandbox, exactly as the gates do
   ([11 §1](11-quality-and-reports.md#gates)); `units.json` gives reward, unit outcomes and regressions.

**Infra errors** (`InfraErrorKind`): sandbox start/copy/exec failures keep the backend's kind; provider errors
after the provider's own HTTP retries are `provider_error`; a verifier without valid `units.json` is
`missing_output` or `verifier_crash`; a verifier-reported infra error keeps its kind. Such rollouts have
`reward = null`, are retried once with the same rollout ID (the retry's trajectory replaces the first), and are
never used for learning. A missing API key or unknown provider is a configuration error, raised before any
rollout.

**Budget.** A `RolloutBudget` is shared by the rollouts of a run. Calibration checks it before every wave of
tasks (spend so far + the wave's upper estimate from the cost model must fit) and stops cleanly otherwise
(`status = "budget_exhausted"`). Inside a rollout the agent stops calling the model once the spend reached the
limit; that rollout is reported as infra error `other` and is not retried. Per call, the provider-reported cost
is used when present (OpenRouter), else the profile's or the packaged prices.

**Accounting.** Each rollout's `usage` holds steps, input/output tokens, wall time and cost; one `llm_cost` event
per rollout carries role `rollout`, tier 0 (the policy under evaluation, not envloom's own LLM use, so no tier
check and no record/replay cache; [10](10-llm-usage-tiers.md)), the run's total and the budget.

**Concurrency.** `runner.max_concurrency` (bounded by `resources.max_parallel_containers`) rollouts run at once;
calibration waves hold that many tasks.

### 5.3 Trajectories (E-11) [DEFAULT]

`envloom.schemas.Trajectory` (JSON Schema `schemas/trajectory.schema.json`), written as canonical JSON to
workspace storage at `trajectories/<owner_id>/<rollout_id>.json` (`trajectory_key()`), where `owner_id` is the
session ID or the calibration run ID, and referenced by `RolloutResult.trajectory_ref`. Fields: `format`
(`envloom-trajectory`), `rollout_id`, `owner_id`, `task_id`, `policy_version`, `harness`, `profile_id`,
`provider`, `model`, `messages` (the full transcript: system prompt, instruction, replies, observations),
`steps` (per step: index of its reply in `messages`, command, exit code, timeout flag, duration, format error,
tokens, cost, finish reason), `exit_reason` (`submitted`, `max_steps`, `timeout`, `context_limit`,
`format_errors`, `budget`, `infra_error`), `usage`, `reward`, `units`, `regressions`, `infra_error_kind`,
`infra_detail`. Owner and rollout IDs are single path segments (`[A-Za-z0-9][A-Za-z0-9._:-]*`). Token IDs and
logprobs are not part of the format (they stay with the trainer's sampler). References that do not have this
key shape (external URIs) are passed through untouched.

### 5.4 Calibration [DEFAULT]

`ws.calibrate` (§1) runs as a job: the design chooses specs; each wave materializes its tasks (gates included;
failures are listed under `skipped`), checks the budget, runs `rollouts_per_task` rollouts per task with
deterministic rollout IDs `<run_id>.<task_id>.<k>` and `group_id = <run_id>.<task_id>`, and records the results
in the catalog under `policy_version = "profile:<profile_id>"`. Then a difficulty model from
`ws.difficulty_model()` starts a **separate chain** (`advance(version, 0, new_chain=True)`), observes the run's
usable results, refits, and the profile's ability (posterior mean and sd of θ) is stored with the run. Files:
`calibrations/<run_id>/plan.json` (`CalibrationPlan`), `result.json` (`CalibrationResult`: status, θ, counts,
cost, per-task summaries with materialization time) and `model.json` (model state). Run IDs are `c-<ULID>`.
Two variants that build the same task (a family dropped masked units) run once; the second is listed under
`skipped` ("same task as ...") and results are attributed to the built spec.
`ws.calibrated_ability(profile_id)` returns the newest run with an ability; sessions and batch generation start
a new chain from it with `advance(..., new_chain=True, prior_mean=m, prior_sd=s)` ([07 §9](07-teacher-sampler.md)).

## 6. Export and import <a id="export"></a>

**Export spec** (YAML):
```yaml
name: eval-v1
seed: 11
select:
  status: valid
  families: [bugfix]
  repos: {include: [...], exclude: [...]}
  difficulty: {profile: "qwen3-14b@mini-swe-agent", p_band: [0.0, 0.2], min_obs: 4}
  tasks: {include: [...], exclude: [...]}
quotas: {per_repo_max: 20, per_family: {bugfix: 1.0}}
splits: {by: repo, val: 0.1, test: 0.2, holdout_repos_to: test}
include: {model_snapshot: true, sampler_state: true, trajectories: false}
formats: [harbor_dir, hf_dataset]
```
Produces `exports/<packet_id>/` with lockfile, tasks (copied or hard-linked), `manifest.jsonl`, `packet.json`,
`model/`, `graph.json`, `reports/`, `datacard.md`, `LICENSES/` ([02 §4.8](02-concepts-and-data-model.md#48-packet-manifest-manifestjsonl-one-line-per-task)).
Packets are immutable ([D-22](00-vision-and-decisions.md#d-22)). A packet can be opened as a read-only workspace
by `Workspace.from_packet(path)` so a client can run an online session on it (data-vendor flow).

**Import:** Harbor task directories or HF datasets of Harbor tasks → `imported` family ([04 §9](04-family-interface.md#9-the-imported-family-v1)).
