# 09 — Reproducibility, caching, resumability

Decision: [D-10](00-vision-and-decisions.md#d-10). Goal: anyone with the same inputs can rebuild the same
artifacts and replay the same decisions, and every claim in a report can be re-verified.

## 1. What is and is not reproducible

| Artifact / decision | Reproducible? | Mechanism |
|---|---|---|
| Onboarding outputs (profile, split, indices) | Yes, given same source + pinned env | Pinned sources, image digests, derived seeds |
| Unit pools | Yes, given same LLM cache | Derived seeds + LLM record/replay |
| Materialized tasks | **Byte-identical** | Deterministic materializer; task ID = content hash |
| Gate results (oracle/nop, determinism) | Yes (re-runnable) | Deterministic verifiers |
| Teacher decisions in a session | **Yes, given the event log** | Decisions are a pure function of (config, seed, event-log prefix) |
| Difficulty-model parameters | Yes, given the event log | Deterministic optimizer settings, fixed iteration order |
| Agent rollouts / training | **No** | Recorded as observations; reports include confidence intervals |

## 2. Seed derivation [DECIDED]

```
seed(scope...) = int.from_bytes(SHA256(global_seed || "/" || "/".join(scope))[:8], "big")
rng(scope...)  = numpy.random.Generator(PCG64(seed(scope...)))
```
Scopes are stable strings, e.g. `("onboard", repo_id, "split")`, `("assets", repo_id, "bugfix", "mutate", fn_qualname)`,
`("materialize", variant_id)`, `("teacher", "proposal", k)` with the session seed as `global_seed` and `k` the
proposal's index [DEFAULT, Phase 3: the session ID is not part of the scope, so two sessions with the same seed
and inputs decide identically]. Adding a repo or a unit therefore never
changes randomness elsewhere. Python's global `random`, `hash()` randomization and dict ordering MUST NOT influence
outputs (use sorted iteration; set `PYTHONHASHSEED=0` in subprocesses).

## 3. Content addressing

IDs per [02 §2](02-concepts-and-data-model.md#2-identifiers). Materializer rules: sorted file writes, normalized line
endings, fixed file modes, no timestamps in generated files (Dockerfiles use pinned digests; `task.toml` contains no
dates), tar archives (if any) with zeroed mtimes and sorted members.

## 4. LLM record/replay cache [DECIDED]

All LLM calls go through `envloom.llm` ([10](10-llm-usage-tiers.md)):
```
key = SHA256(canonical_json({provider, model, request_params_without_secrets, messages, tools, tier, role, seed_path}))
cache/llm/<key>.json = {request, response, usage, created_at, tool_version}
```
- Modes: `record` (call and store; default), `replay` (only read; a miss is an error), `refresh` (call and overwrite).
- A workspace can be shipped with its cache so others rebuild byte-identical units without API access.
- Even at temperature 0 LLM outputs vary between calls; the cache, not sampling settings, provides determinism. Some
  providers reject sampling parameters entirely (e.g. the Anthropic API rejects `temperature`/`top_p` on all models
  from 2026-10-21; verify), so sampling params are optional per provider.

## 5. Pinning

Record and pin: tool version, family versions, Harbor version, Docker base image digests, Python and dependency
locks for each repo environment, model IDs and provider for every LLM call and calibration profile. Reports and
packets embed these.

## 6. Resumability <a id="resumability"></a>

- Every job (onboarding step, unit generation, materialization, gate run, calibration rollout) is keyed by the hash
  of its inputs; results are written atomically (write temp → fsync → rename) and recorded in the catalog.
- Re-running any command skips completed jobs and resumes failed/incomplete ones.
- Sessions resume from the latest snapshot plus the tail of the event log; snapshots are taken every
  `session.snapshot_every` events [DEFAULT 500] and on `advance`/`close`.
- `envloom replay --session X` rebuilds model and teacher state from the log and checks every recorded decision
  matches (a CI test does this on fixture logs).

### 6.1 Session event log, snapshots and replay [DEFAULT, Phase 3]

Keys under `sessions/<session_id>/` (all **write-once**, so they work on object stores without rename or
append, E-22):

| Key | Content |
|---|---|
| `session.json` | `SessionRecord`: ID, name, seed, initial policy version, config hash, tool version |
| `config.yaml` | Frozen effective configuration (hash in `session_started`) |
| `context.json` | The teacher's frozen view: training/holdout repos, eligible families per repo, goal, initial archive, a digest of each unit pool |
| `global_prior.json` | Copy of the workspace difficulty prior at creation (so a later prior export cannot change replay) |
| `events/<first_seq>.jsonl` | Log **segments**: every public session call that changed state writes exactly one segment (canonical JSON lines) before it returns |
| `snapshots/<next_seq>.json` | State after every event with `seq < next_seq`: difficulty model `state_dict`, teacher `state_dict`, session bookkeeping |

The catalog row (`sessions` table, migration 0002) is the commit point of creation and holds the lease.

- **Engine.** Session state changes only by applying logged events to a deterministic engine
  (`envloom.session.engine`). Primary events: `policy_advanced`, `proposal`, `batch_delivered`, `materialized` /
  `materialize_failed` (with the spec), `rollouts_reported` (one per `report` call: batch boundaries matter to the
  online update), `holdout_probe_requested`, `teacher_settings_changed`, `session_state_changed`. Derived,
  informational events (`session_started`, `budget_exhausted`, `snapshot`, `exploration_adjusted`) change
  nothing when applied. `exploration_adjusted` events are drained from the teacher after the call that caused
  them; replay drains the teacher the same way and discards the result (the teacher state check covers it).
- **Background work never leaks timing into decisions.** A prefetch or selected-spec build that finishes is
  invisible until the session ingests it at the start of its next call and logs `materialized`. Readiness,
  substitutions, the archive and the ready buffer are therefore functions of the log prefix. Units come from the
  catalog (content-addressed); a changed pool digest is logged as a warning.
- **No RNG positions.** Every decision RNG is derived from the session seed and a scope naming the decision
  (`("teacher", "proposal", k)`, `("teacher", "prefetch", next_seq)`), so snapshots store none.
- **Resume** (E-05): take the lease, load the latest snapshot, apply the segments after it (recomputing and
  checking every proposal and delivery on the way), then log `session_started` with `resumed: true`. A crash
  loses at most the call in progress, whose result never reached the caller; the trainer repeats it.
- **Replay** (`ws.replay_session(name, teacher=..., until_seq=None)`): start from the frozen files without a
  snapshot, apply every event, recompute each `proposal` (teacher with the same RNG scope) and `batch_delivered`
  (substitution rule) and compare canonical JSON; a difference raises `ReplayMismatchError`. The report includes
  a digest of the final model, teacher and session state, equal to the live session's. Read-only; no lease.
- The teacher contract makes this possible: `propose` is a pure function of (teacher state, context, request,
  model state, rng), `prefetch_targets` does not change state, and `state_dict` round-trips exactly.
- [LATER] Compacting segments into one object per snapshot interval; per-worker logs merged on load
  ([01 §6](01-architecture.md#6-concurrency-and-process-model)).
