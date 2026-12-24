# 14 — Roadmap

Phases are ordered by dependency and risk. Each has deliverables and **exit criteria** that a reviewer can check.
Parallelizable work streams are noted so several agents can work at once.

## Phase 0 — Specification and interfaces <a id="phase-0"></a>

**Deliverables**
1. This spec (`docs/`), reviewed by the owner.
2. Python package skeleton (`pyproject.toml`, `src/envloom/…` per [01 §4](01-architecture.md#4-package-layout-default)).
3. **Interface stubs** with docstrings and type hints, no logic:
   pydantic models from [02](02-concepts-and-data-model.md) and [12](12-config-reference.md); `Family` protocol and
   `CompositionRule`/`Gate` types from [04](04-family-interface.md); `Workspace`, `Session`, `TaskSource`,
   `RolloutResult`, `TargetProfile` from [08](08-api-and-integrations.md); difficulty model interface
   (`observe`, `refit`, `predict`, `sample`) from [06](06-difficulty-model.md); teacher interface (`propose`) from [07](07-teacher-sampler.md).
4. JSON schemas exported from the models (`schemas/`), including `units.json` and event-log records.
5. **Spikes** (each a short written note under `docs/spikes/`):
   - S1 Harbor: latest version, task schema changes since 0.15.0, network allowlist support, separate verifier
     environment, `artifacts`, running `oracle`/`nop`/`mini-swe-agent`/`claude-code` agents, cloud backends → pin (Q-03).
   - S2 Trainer adapters: SkyRL `HarborGenerator`/`GeneratorInterface`, verifiers `HarborTaskset`, OpenEnv, TRL —
     where a dynamic task source and result callback can hook in; how eval-only rollouts and masking work (Q-02).
   - S3 Models: hosting and prices for Qwen3-14B / Qwen3-8B / Qwen3.8-27B (OpenRouter, Groq, DeepInfra, Together…),
     context limits, tool-calling quality in mini-swe-agent; Haiku 5.5 pricing confirmation (Q-04).
6. Test plan and CI skeleton (lint, type check, unit tests, schema tests).

**Status (2026-11-30):** deliverables 2, 3, 4 and 6 are implemented (`src/envloom/schemas`, `config`,
`families/base.py`, Protocols in `difficulty`/`teacher`/`session`/`llm`/`runner`, `schemas/*.schema.json`, CI).
Deliverable 5 (spikes S1–S3) is pending; deliverable 1 awaits owner review.

**Exit criteria:** stubs import cleanly and type-check; schemas generated; spikes answer Q-02/Q-03/Q-04 with
recommendations; open questions list updated.

## v0.1 milestone: the embeddable core

v0.1 is the first version others can build on. It is reached at the end of Phase 4 and includes: workspace with
pluggable storage (local, S3-compatible) and catalog (SQLite, PostgreSQL); jobs and event sinks; onboarding of
public, private, local and curated repos; three families (`bugfix`, `testwrite`, `reconstruct`); the difficulty
model and teacher; online sessions **and** batch generation; the Harbor runner; export/import; the verifiers and
SkyRL adapters; reports. API, schemas and plugin protocols are then under semver ([17 §5](17-extensibility-and-embedding.md)).
Phases 5–6 validate and harden.

## Phase 1 — Foundations, onboarding, families, materialization, gates (no models)

Streams (parallel; each owns its package):
- (a) **Foundations:** `Storage` (local + S3-compatible via fsspec), `Catalog` (SQLAlchemy: SQLite + PostgreSQL,
  migrations), content store, event bus + JSONL/callback sinks, `JobHandle` + in-process executor, LLM client with
  record/replay cache and tiers.
- (b) **Sandbox + onboarding:** `SandboxBackend` on Harbor 0.27.0 (first task: docker smoke test per S1);
  onboarding pipeline incl. private-git credentials, visibility, family eligibility, curated registry (≥ 10
  entries: the 5 known libraries plus candidates).
- (c) **bugfix** assets (mutators, gates, grounding, naturalization, equivalence) + materializer + verifier.
- (d) **testwrite** and **reconstruct** assets + materializers + verifiers (share the mutation and coverage code
  with (c)).
- (e) Reports v0 + cost dry-run v0.
**Exit:** 10 repos onboarded (5 known + 5 new; feasibility reports) on both local and S3-compatible storage
(tested against a local SeaweedFS S3 container; MinIO images are no longer pullable) and both catalogs (SQLite, PostgreSQL container); asset pools for all
three families; any variant spec materializes deterministically; all gates pass on sampled variants;
byte-identical rebuild from seed + LLM cache.

## Phase 2 — Difficulty model and simulator

IRT v1 + Beta fallback + metrics; `envloom.sim` simulated students; replay harness. Embedding requirements E-01–E-04,
E-22 ([17 §6](17-extensibility-and-embedding.md)).
**Exit:** E1 results (recovery, calibration, sensitivity); model API used by a stub teacher.
**Status (2026-12-10):** E1 done ([spike](spikes/E1-simulated-students.md), summary in
[13 §E1](13-evaluation-plan.md#sim)); the stub teacher (`envloom.sim.curriculum`) uses `Workspace.difficulty_model()`
on a synthetic workspace. Open: cold refit at 10⁷ unit observations above the 60 s target ([06 §8](06-difficulty-model.md)).

## Phase 3 — Teacher, sessions, batch generation, runner, calibration

Teacher scoring/selection/caps/overfitting detector (incl. module-level holdout for few repos) and goal-driven
family mix; sessions with event log, snapshots, replay; prefetch workers; runner on `SandboxBackend`;
`calibrate` and **`generate`** (batch mode) with budgets; HTTP service. Embedding requirements E-05–E-15
([17 §6](17-extensibility-and-embedding.md)).
**Exit:** E2 completed; a full online session runs end to end with our runner acting as the trainer; batch
generation returns N in-band tasks for a fixed profile within budget; replay reproduces all decisions.
**Status (2026-12-24):** built: `BanditTeacher` wired into sessions by default, sessions (event log, snapshots,
leases, replay, budgets, pause/resume/stop), the built-in runner, `calibrate` (anchor and teacher designs),
`generate`, runner-driven sessions (`envloom.session.driver`), the HTTP service (`envloom serve`, `envloom[http]`)
and the session CLI; E-05–E-15 done ([17 §6](17-extensibility-and-embedding.md)). Exit tests: on a synthetic
workspace (default suite, ~5 s) a bandit session at scale survives a crash, replays exactly and has a zero-variance
group share of 0.14 vs 0.34 for the uniform teacher; on minilib (`slow`, ~30 s) an online session with our runner as
the trainer against a fake OpenAI-compatible model (crash/resume, replay, trajectories, eval-only probes) and batch
generation for a fake profile within budget; an HTTP round trip (default suite). **Open:** E2 itself (paid):
`scripts/e2_unbuilt_variants.py` is ready and was dry-run end to end with a fake model; the default plan (3 repos x
40 variants x 4 rollouts x 2 cheap profiles = 960 rollouts) is estimated at $3.8–$167 with the packaged token
range, so it runs under a hard `--budget-usd` cap ([13 §E2](13-evaluation-plan.md)) after the owner's approval.

## Phase 4 — Integrations and export → **v0.1 release**

Adapters (verifiers/prime-rl and SkyRL first; OpenEnv, TRL next), examples, export specs/lockfiles/packets, HF
export, importer, data card, review hook, OpenTelemetry sink, plugin entry points for every interface, API
reference docs. Embedding requirements E-16–E-21 ([17 §6](17-extensibility-and-embedding.md)).
**Exit:** an example training script per supported trainer runs a few steps against a small model; packets
round-trip (export → open as workspace → session); a third-party plugin example (storage or sink) works from a
separate package; v0.1 tagged and published.

## Phase 5 — Stand-in ladder experiment (E3) and hardening

**Exit:** E3 report; documentation site; performance and scale tests (≥ 100 repos, 10⁵ units on PostgreSQL).

## Phase 6 — GPU pilot (E4)

**Exit:** training results vs baselines; decision on next families and languages.

## Later versions [LATER]

**v1.x families:** `detect` promoted from test-only, `docsaudit`, `prreview`, `perfreg`, `repro`, feature
implementation, API migration ([04 §7](04-family-interface.md#7-families-catalogue)).
**Unit sources:** history reversion; cross-function units; symptom-only bug reports as instructions.
**Difficulty model:** multi-skill ability, 2PL, hyperparameter learning, learned feature priors with code embeddings,
learning-progress estimation.
**Teacher:** learned teacher from event logs across runs; learning-progress signals (absolute advantage, parameter
change); LLM environment designer for new unit types gated by validators.
**Platform:** other languages; applications/services repos; agentic environment setup; sandboxing of import-time
code in verifiers; generic hint ladders for imported tasks; UI on top of JSON reports; hosted option for vendors.
