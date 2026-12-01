# Phase 0 Specification — index

> Project name: **`envloom`** ([D-01](00-vision-and-decisions.md#d-01)) — a loom that weaves many task variants
> from the same threads (units). Python package, CLI and import name are all `envloom`.

This folder is the **single source of truth** for building the tool. It is written so that an engineer or agent
starting with **no other context** can pick up any part of the work.

> **Agents:** this file and [`AGENTS.md`](../AGENTS.md) (process, conventions, workflow) are **mandatory reading**
> before any work. Read the detailed documents below only as your task requires (AGENTS.md §3 maps tasks to docs).

Detailed documents:

| # | Document | What it covers |
|---|---|---|
| 00 | [Vision and decisions](00-vision-and-decisions.md) | Problem, users, goals and non-goals, **decision log with reasoning** |
| 01 | [Architecture](01-architecture.md) | Layers, offline vs online flow, components, package layout, tech stack |
| 02 | [Concepts and data model](02-concepts-and-data-model.md) | Glossary, IDs, schemas for every persistent object |
| 03 | [Repo onboarding](03-repo-onboarding.md) | Turning a repository into a validated, reusable asset base |
| 04 | [Task family interface](04-family-interface.md) | The plugin contract every task type implements (units, variants, composition, verifier) |
| 05 | [Bug-fix family (v1)](05-bugfix-family.md) | The only family shipped in v1, in full detail |
| 06 | [Difficulty model](06-difficulty-model.md) | Unit-level IRT model, policy versions, staleness, fallbacks |
| 07 | [Teacher / sampler](07-teacher-sampler.md) | How tasks are chosen and created on demand during training |
| 08 | [API and integrations](08-api-and-integrations.md) | Python API, CLI, HTTP service, trainer adapters, event log |
| 09 | [Reproducibility and caching](09-reproducibility-and-caching.md) | Seeds, content addressing, LLM record/replay, resumability |
| 10 | [LLM usage tiers](10-llm-usage-tiers.md) | Where LLMs may be used, per-family/per-role toggles |
| 11 | [Validation, anti-hacking, reports](11-quality-and-reports.md) | Gates, reward-hacking defenses, human review, reports, data cards, cost dry-run |
| 12 | [Configuration reference](12-config-reference.md) | Full YAML schema with defaults |
| 13 | [Evaluation plan, targets, budget](13-evaluation-plan.md) | How we prove it works, calibration targets, $ budget |
| 14 | [Roadmap](14-roadmap.md) | Phases with exit criteria, later versions, research directions |
| 15 | [Open questions and risks](15-open-questions-and-risks.md) | Unresolved items, owners, how to resolve |
| 16 | [Prior work and archive map](16-prior-work-and-archive.md) | Landscape, papers to borrow from, where reusable code/lessons live in `archive/` |
| 17 | [Extensibility, embedding, usage modes](17-extensibility-and-embedding.md) | Pluggable storage/catalog/sandbox/jobs/events/inference, batch generation, repo sources and scale, goals → family mix |
| 18 | [Test-writing family (v0.1)](18-testwrite-family.md) | Tests scored by held-out mutation kill rate |
| 19 | [Reconstruction family (v0.1)](19-reconstruct-family.md) | Re-implement removed functions; codebase specialization |

## Conventions

- **MUST / SHOULD / MAY** follow RFC 2119 meaning.
- Every decision has an ID `D-NN` defined in [00](00-vision-and-decisions.md). Other docs cite it instead of
  re-arguing it. If you need to change a decision, edit the decision log first and note the reason.
- Status tags used throughout:
  - **[DECIDED]** — agreed with the project owner; do not change without updating the decision log.
  - **[DEFAULT]** — a proposed default an implementer may refine if they record why.
  - **[OPEN]** — not settled; see [15](15-open-questions-and-risks.md).
  - **[LATER]** — explicitly out of scope for v1; documented so v1 does not paint us into a corner.
- Facts about external tools, models and prices were gathered in Nov 2026 and are marked **(verify)** where
  they must be re-checked before code depends on them.

## One-paragraph summary

`envloom` is an open-source (Apache-2.0) Python tool that turns real Python repositories into **validated,
deterministic, Harbor-format RL environments for software-engineering agents**, and — its main contribution —
**creates and selects those environments on demand during training** so each one sits at the current
policy's learning frontier. Repositories are onboarded once into reusable *asset pools* of small *units*
(e.g. planted bugs with their killing tests and the doc passage they contradict). A *task family* composes
units plus *knobs* into task *variants*. A *unit-level difficulty model* (item response theory with one
ability per policy checkpoint) learns from the rollouts the trainer is already doing and predicts the pass
rate of variants that have never been built or run. A *teacher* (a Bayesian structured bandit) uses those
predictions to propose batches that maximize learning signal while enforcing coverage across repositories and
avoiding overfitting. Trainers integrate through a small `TaskSource` + `report()` API with adapters for
SkyRL, Prime Intellect verifiers/prime-rl, OpenEnv, TRL and plain Python/HTTP. Static, calibrated *packets*
can be exported for evaluation or for data vendors, and batch generation produces calibrated environments for a
fixed model in one call. v0.1 ships three families (bug find-and-fix, test writing, function reconstruction) on a
family-agnostic core. Every infrastructure dependency (storage, catalog, sandboxes, jobs, event sinks, inference)
is pluggable, so services can be built on top of envloom ([17](17-extensibility-and-embedding.md)).

## What Phase 0 must deliver

Phase 0 is the specification phase. Its deliverables and exit criteria are in [14-roadmap.md](14-roadmap.md#phase-0).
In short: these documents, reviewed; Python interface stubs (Protocols + pydantic models) matching
[02](02-concepts-and-data-model.md), [04](04-family-interface.md) and [08](08-api-and-integrations.md);
and three short technical spikes (Harbor version pin, trainer adapter APIs, model hosting/prices).
