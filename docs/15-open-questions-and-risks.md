# 15 — Open questions and risks

## Open questions

| ID | Question | How to resolve | Needed by |
|---|---|---|---|
| Q-01 | Name is `envloom` ([D-01](00-vision-and-decisions.md#d-01)). Remaining: GitHub owner (org `envloom` is taken), reserve the PyPI name, check domains/trademarks | Owner: register PyPI placeholder and repo owner | Before v0.1 release |
| Q-02 | Exact hook points in SkyRL, verifiers/prime-rl, OpenEnv, TRL for a dynamic task source, result callback, eval-only rollouts and infra-error masking | **Answered by [S2](spikes/S2-trainer-integrations.md)** (verifiers `INFINITE` taskset; SkyRL generator subclass; TRL reward side channel; OpenEnv server). Follow-ups in Phase 4 | Phase 0 |
| Q-03 | Harbor version to pin; schema changes since 0.15.0; network allowlist; cloud backends | **Resolved: Harbor 0.27.0** ([S1](spikes/S1-harbor.md)); confirm with a docker smoke test at the start of Phase 1 | Phase 0 |
| Q-04 | Hosting, price and context limits for Qwen3-14B (and ladder models); whether 32K context suffices for our tasks with mini-swe-agent; Haiku 5.5 price confirmation | **Partly answered by [S3](spikes/S3-models-and-pricing.md)** (prices, context). Smoke test done 2026-11-30 (~$0.08; all plumbing works). Remaining: measure on a realistic variant in Phase 1 | Phase 0 / early Phase 1 |
| Q-05 | Correlation structure of per-unit outcomes within a rollout — is one rollout random effect enough? | E2 data; compare to richer models | Phase 2–3 |
| Q-06 | When to enable multi-skill abilities (e.g. per op class) | Group calibration diagnostics in E2/E3 | Phase 3 |
| Q-07 | Which 5 new repos | Run onboarding on ~15 candidates; pick 5 diverse ones that pass feasibility (different domains: e.g. CLI, data validation, text processing, networking-free utilities, numerics) | Phase 1 |
| Q-08 | Should the visible/hidden split be per repo (v1) or per task (knob)? | Revisit after E3 | Later |
| Q-09 | Grounding judges: which two model families give the best agreement/cost | Measure on the 5 known repos against the prior project's audited set | Phase 1 |
| Q-10 | Do trainers commonly support eval-only probes inside RL loops; if not, what fallback for the holdout detector | **Answered by [S2](spikes/S2-trainer-integrations.md):** no trainer exposes eval-only probes; default to user-supplied held-out evals ([07 §5](07-teacher-sampler.md#overfitting-detector)) | Phase 3 |
| Q-11 | Packaging of task images for labs (registry pushes vs build-from-Dockerfile) | **Mostly answered by [S1](spikes/S1-harbor.md)/[S2](spikes/S2-trainer-integrations.md):** support both Dockerfile and pushed `docker_image` (verifiers requires a pullable image); registry is user-configured | Phase 4 |
| Q-12 | Contents of the curated public-repo registry (D-31): which repos, pinned refs, how often re-vetted | Start with the 5 known libraries + Q-07's picks; grow via onboarding reports | Phase 1 |
| Q-13 | Minimum repo profile envloom should accept (no prose docs, few tests, applications rather than libraries) and what each family needs | Measure eligibility across ~20 diverse repos incl. applications; adjust thresholds per family | Phase 1 |
| Q-14 | Is SQLAlchemy enough for all catalog targets, or do some (e.g. SQL services reachable only over HTTP) need custom `Catalog` implementations? | Keep the `Catalog` protocol narrow so custom implementations stay small; document it | Phase 1 |
| Q-15 | Large private codebases: monorepos, multi-package repos, slow test suites | Sharding by package; test-selection by coverage; per-repo time budgets | Phase 3–5 |

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Synthetic bugs judged unrealistic (the reason Repo2RLEnv dropped them) | Adoption | Naturalization with equivalence proof; LLM-authored units; history reversion later; report realism metrics; E4 shows transfer to real-bug benchmarks |
| Memorization of popular upstream libraries | Inflated pass rates; less transfer | Renaming, fresh history, naturalization; record popularity; include less popular repos; held-out repos |
| Weak student solves nothing (all groups 0/8) | No learning signal | XS variants, hints, stated count; teacher moves along knobs; choose a stronger student (fallback model) |
| Difficulty model miscalibrated on new repos | Wasted rollouts | Hierarchical priors; ECE guard with Beta fallback; information bonus; workspace-global feature model improves over time |
| Materialization latency stalls trainers | Throughput loss | Precomputed unit patches (D-23); prefetch buffer; substitute ready candidates |
| Verifier infra failures counted as failures | Corrupted rewards and calibration | `infra_error` flag + masking (D-18); generous timeouts; resource reservations |
| Reward hacking (editing tests, importing upstream copies, import-time tricks) | Invalid training signal | Separate verifier, stripping, pristine tests, tamper and upstream-copy signals ([11 §2](11-quality-and-reports.md#anti-hacking)) |
| Fast-moving field (similar tools/papers appear) | Novelty and adoption | Ship early; integrate rather than compete (accept imported tasks; adapters for all major trainers) |
| Labs build in-house | Adoption | Library-first, minimal integration effort, permissive license, strong reports |
| Budget overrun during development | Owner constraint | Mandatory dry-runs and budgets; experiments sized to $50/month |
| Licensing of derived data | Legal | License checks at onboarding; notices in every task and packet; copyleft repos require review |
| Security of running untrusted agent code | Host compromise | Containers with no network in verification; resource limits; documented threat model; stronger sandboxing later |
