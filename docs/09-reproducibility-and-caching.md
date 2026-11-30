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
`("materialize", variant_id)`, `("teacher", session_id, "proposal", seq)`. Adding a repo or a unit therefore never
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
