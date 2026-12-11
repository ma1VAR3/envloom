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
    profile=TargetProfile.load("profiles/qwen3.8-27b.yaml"),
    n=200,
    band=(0.25, 0.75),
    goal="codebase_specialization",
    budget_usd=25,
)
tasks = gen.wait()  # list of task handles with difficulty estimates; export with ws.export(...)
ws.estimate_cost(plan="assets")  # dry run (11)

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
prof = TargetProfile.load("profiles/qwen3-14b-mini-swe.yaml")
ws.calibrate(profile=prof, preset="frontier_eval", budget_usd=20)  # runs rollouts via runner
ws.export(spec="exports/eval-v1.yaml")  # -> packet dir (immutable)
ws.import_tasks("path/or/hf-dataset")  # imported family
```

`TaskSource` is also a plain Python iterator (`for handle in source:` yields single tasks with the configured group
size) and exposes `as_torch_dataset()` (an `IterableDataset`) for trainers that expect datasets [LATER].

### 1.1 Sessions as built (Phase 3) [DEFAULT]

```python
sess = ws.session("grpo-01", policy_version="step-0", teacher=factory,  # create or resume (same name)
                  config={"teacher": {...}, "session": {"budgets": {"max_rollouts": 100_000}}})
batch = sess.task_source().next_batch(32, timeout=0)   # TaskBatch (a list) with .status
batch.status        # "full" | "partial" | "empty" | "paused" | "stopped" | "exhausted"
sess.report(results)                    # RolloutResult list; may be from older policy versions
sess.advance("step-50", train_steps=50)
sess.holdout_tasks()                    # eval-only probes (docs/07 §5); report with is_eval_only=True
sess.status()                           # SessionStatus, schema in schemas/session_status.schema.json
sess.pause(); sess.resume(); sess.stop()
sess.update_settings({"band": [0.2, 0.8], "group_size": 16})   # logged event (E-10)
sess.predict(task_id_or_spec); sess.siblings(task_id, "easier"); sess.snapshot(); sess.close()
ws.replay_session("grpo-01", teacher=factory)   # recompute every decision from the log
```

- **Creation and resume.** `ws.session(name, ...)` creates the session if the name is new (then
  `policy_version` is required) and resumes it otherwise, from storage alone: the latest snapshot plus the log
  tail ([09 §6](09-reproducibility-and-caching.md#resumability)). `config` (a YAML path or a mapping merged over
  the workspace config) and `seed` are frozen at creation; on resume they must be omitted or equal. A different
  `policy_version` on resume is recorded as an `advance` with zero steps. The default seed is derived from the
  workspace seed and the session name, so two sessions with the same seed and inputs decide identically.
- **Teacher.** `teacher=` is a factory `(TeacherContext, TeacherConfig) -> Teacher` (contract in
  `envloom.teacher.base`); pass the same one on resume and replay. The session builds the workspace-backed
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
  Eval-only probe results go to the teacher (its overfitting detector compares them with feature-prior
  predictions for held-out units) but, for now, not to the difficulty model
  (`envloom.session.engine.LEARN_FROM_EVAL_ONLY = False` [DEFAULT]; this departs from
  [06 §2.4](06-difficulty-model.md) and is settled when the real teacher is integrated).
  Rollouts with `infra_error` are counted but never learned from (D-18); a result is attributed to its own
  `policy_version`, however late it arrives (D-19); an already reported `rollout_id` is ignored and counted as
  a duplicate; an unknown task ID fails the whole call without recording anything. `trajectory_ref` must be
  `None`, an external URI (`scheme://...`, passed through) or `trajectories/<session_id>/<rollout_id>.json`
  in workspace storage (E-11, `envloom.session.trajectory_key`). Verifier `signals` travel with each result
  into the `rollouts_reported` event (E-12). Results are also indexed in the catalog.
- **Budgets** (`session.budgets.max_rollouts`, `max_cost_usd`, counted over every reported rollout and
  `usage.cost_usd`): when one is reached the session logs `budget_exhausted` and stops proposing; reports are
  still accepted (E-08). `pause()`/`resume()` toggle proposing; `stop()` is final.
- **Single writer.** A session holds a lease in the catalog (E-06, `session.lease_ttl_s`, renewed every third
  of it by a heartbeat thread). A second writer gets `SessionLeaseError` until the owner closes or its lease
  expires; a writer that lost its lease is fenced and cannot append. One session object serializes its calls
  (thread-safe); the HTTP service ([§3](#3-http-service-optional-envloomhttp)) wraps one.
- **`status()`** returns `SessionStatus` (versioned; E-07): ability of the current version with a 90%
  interval; predicted (before learning) versus observed mean reward overall and for the current version;
  completed groups and the zero-variance share; coverage (repos used, units seen, repo and family shares);
  holdout probes and the train/holdout residual gap; prefetch pending/ready/failed; counters; budgets; log
  position; lease; and `teacher`, the teacher's own `diagnostics()` (e.g. train/holdout ability and gap) if it
  provides that optional method.
- **Teacher hooks.** Besides the `Teacher` protocol the session calls two optional methods if present:
  `drain_adjustments()` after every `propose`, `observe` and `advance` (each item, an
  `ExplorationAdjustedPayload` or its dict, is logged as an `exploration_adjusted` event) and `diagnostics()`
  for `status()`. Materialized held-out probe tasks appear in `TeacherContext.archive()` so the teacher can look
  its probes up; the session never delivers them in training batches.
- **Events.** Every session event carries `session_id` and the log's own `seq`, and is delivered to the
  workspace's sinks (`ws.subscribe`). `model_updated` events of a session's model are derived and go to the
  workspace bus only (workspace sequence numbers).

**Asynchrony:** trainers may report results from older policy versions after `advance`; every result carries its
`policy_version`, and the model attributes it correctly. `next_batch` never blocks on materialization unless asked
to (`timeout`); missing tasks are substituted by ready ones (§1.1).

**Thread/process safety:** one `Session` object owns state. Multiple trainer workers call it via the HTTP service or
write per-worker event logs that the session merges ([01 §6](01-architecture.md#6-concurrency-and-process-model)).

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
  envloom tasks [list|validate <task>]
✓ envloom families [list|config <name> [--schema] [-w ws]]
✓ envloom catalog migrate          envloom catalog rebuild
✓ envloom report [onboarding|assets|workspace|tasks] [files... | -w ws] [--json] [--out dir]
  envloom report [session <name>|export <packet>|datacard <packet>]
✓ envloom cost estimate [--profile ...] [--tasks N --rollouts K] [--units N --family F] [--budget X]
✓ envloom schemas export <dir>     envloom version
  envloom session [create|resume|status|report-file <results.jsonl>|advance <version>|close] --name ...
  envloom serve --session <name> [--host --port]        # HTTP service
  envloom calibrate --profile <yaml> [--preset ...] [--budget-usd X] [--repos ...]
  envloom generate --profile <yaml> -n N [--band LO HI] [--goal G] [--families ...] [--budget-usd X]
  envloom jobs [list|show <id>|cancel <id>]
  envloom export --spec <yaml>      envloom import <dir|hf-dataset>
  envloom review [queue|show|approve|reject] ...
  envloom replay --session <name> [--until-seq N]       # reproduce decisions from the event log
  envloom doctor                                        # environment checks (docker, harbor, disk, versions)
```

`envloom tasks sample` is a stand-in for the teacher: it draws random valid unit sets with default
knobs, deterministically from the workspace seed, so tasks can be built and inspected before Phase 3.
`envloom onboard` exits with 1 if any reference failed and prints each failure's reason.

## 3. HTTP service (optional, `envloom[http]`)

`envloom serve` exposes (JSON, pydantic schemas published as OpenAPI):
- `POST /v1/sessions/{name}/propose {n}` → task handles (with a download URL or shared-filesystem path)
- `POST /v1/sessions/{name}/report [RolloutResult]`
- `POST /v1/sessions/{name}/advance {policy_version, train_steps}`
- `GET  /v1/sessions/{name}/status`, `GET /v1/tasks/{task_id}` (tarball), `GET /v1/predict?...`
Auth: static bearer token from config; bind to localhost by default.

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

Used for offline calibration and gate checks (not for online training). Wraps Harbor (`harbor run` with an
agent and model per `TargetProfile`; `oracle`/`nop` agents for gates). Pluggable backends via Harbor's
environment backends (local Docker by default; cloud sandboxes where Harbor supports them). Concurrency limits,
per-run timeouts, budget enforcement (stop when `budget_usd` would be exceeded by the next batch's estimate),
and infra-error classification (retry once on infra errors, never count them as failures).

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
