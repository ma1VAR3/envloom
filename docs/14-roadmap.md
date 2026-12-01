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

## Phase 1 — Workspace, onboarding, bugfix assets, materialization, gates (no models)

Streams (parallel): (a) workspace/catalog/content store/seeds/LLM cache; (b) onboarding pipeline; (c) bugfix unit
generation (mutators, gates, grounding, naturalization, equivalence); (d) materializer + verifier template + gates;
(e) reports v0 + cost dry-run v0.
**Exit:** 10 repos onboarded (5 known + 5 new candidates; feasibility reports); asset pools built; any variant spec
materializes deterministically; all gates pass on sampled variants; byte-identical rebuild from seed + LLM cache.

## Phase 2 — Difficulty model and simulator

IRT v1 + Beta fallback + metrics; `envloom.sim` simulated students; replay harness.
**Exit:** E1 results (recovery, calibration, sensitivity); model API used by a stub teacher.

## Phase 3 — Teacher, sessions, TaskSource, prefetch, runner, offline calibration

Teacher scoring/selection/caps/overfitting detector; sessions with event log, snapshots, replay; prefetch workers;
runner wrapping Harbor; `calibrate` with budgets; HTTP service.
**Exit:** E2 completed; a full online session runs end to end with our runner acting as the trainer; replay
reproduces all decisions.

## Phase 4 — Integrations and export

Adapters (SkyRL, verifiers/prime-rl first; OpenEnv, TRL next), examples, export specs/lockfiles/packets, HF export,
importer, data card, review hook.
**Exit:** an example training script per supported trainer runs a few steps against a small model (can use a tiny
model on CPU or a hosted endpoint); packets round-trip (export → open as workspace → session).

## Phase 5 — Stand-in ladder experiment (E3) and hardening

**Exit:** E3 report; documentation site; v0.1 release (Apache-2.0).

## Phase 6 — GPU pilot (E4)

**Exit:** training results vs baselines; decision on next families and languages.

## Later versions [LATER]

**v1.x families:** `testwrite` (mutation-score test writing; reuses mutant pools; black-box/white-box knobs;
anti-overfitting via semantics-preserving rewrite), `detect` promoted from test-only, `docsaudit`, `prreview`,
`reconstruct`, `perfreg`, `repro` ([04 §7](04-family-interface.md#7-families-catalogue)).
**Unit sources:** history reversion; cross-function units; symptom-only bug reports as instructions.
**Difficulty model:** multi-skill ability, 2PL, hyperparameter learning, learned feature priors with code embeddings,
learning-progress estimation.
**Teacher:** learned teacher from event logs across runs; learning-progress signals (absolute advantage, parameter
change); LLM environment designer for new unit types gated by validators.
**Platform:** other languages; applications/services repos; agentic environment setup; sandboxing of import-time
code in verifiers; generic hint ladders for imported tasks; UI on top of JSON reports; hosted option for vendors.
