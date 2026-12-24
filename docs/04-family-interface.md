# 04 — Task family interface

Every task type is a **family plugin**. The core (difficulty model, teacher, sessions, export) only sees the
abstractions defined here ([D-06](00-vision-and-decisions.md#d-06)). v1 ships `bugfix` ([05](05-bugfix-family.md)),
a test-only `detect` family, and `imported` (opaque Harbor tasks).

## 1. Core idea

> A task = a **set of units** drawn from a repo's asset pool + **knob values**, materialized into a Harbor task
> whose verifier reports an outcome **per unit**.

This single shape lets one difficulty model and one teacher serve every family:
- per-unit outcomes give dense observations ([06](06-difficulty-model.md));
- a **composition rule** says how unit success relates to task success, so pass rates of unbuilt variants can be predicted;
- knobs are the levers the teacher moves to make a task easier or harder without changing units.

## 2. The contract [DECIDED shape; signatures in code]

The normative signatures are the `typing.Protocol`s in
[`src/envloom/families/base.py`](../src/envloom/families/base.py) (Phase 0 stubs). Summary:

| Member | Purpose |
|---|---|
| `name`, `version` | Unique lowercase name; `version` is bumped when materialization/verifier semantics change (it is part of variant IDs) |
| `config_model() -> type[BaseModel]` | Validates `families.<name>` in the config. The core keeps family config as a raw mapping, so it never imports a family |
| `eligible(repo) -> (bool, reason)` | Whether the family can build units for this repo ([17 §4](17-extensibility-and-embedding.md#4-goals-and-family-mix)); ineligible families are skipped and the goal's weights renormalized |
| `build_assets(repo, ctx: BuildContext) -> AssetPoolSummary` | Offline, model-independent; idempotent and resumable; uses `ctx.rng(scope…)` / `ctx.llm` |
| `knob_schema()`, `knob_directions()` | Pydantic model of knobs; whether each knob makes tasks harder when increased |
| `constraints() -> VariantConstraints` | Min/max units, hidden fraction, required visible units (exclusivity is per unit via `Unit.exclusivity_keys`) |
| `composition(reward_mode) -> CompositionRule` | See §4; built-ins in `envloom/families/composition.py` |
| `unit_features(unit)` | Inputs to the difficulty prior |
| `materialize(spec, out_dir, ctx: MaterializeContext) -> MaterializeResult` | On demand, CPU only, deterministic, no LLM (D-23); may drop masked units and return a re-derived spec |
| `gates() -> Sequence[Gate]` | Family-specific gates added to the common ones ([11](11-quality-and-reports.md)). [DEFAULT, Phase 3] A family without a repo image or verifier (the simulation-only `synthetic` family) sets the optional attribute `common_gates = False`: materialization then runs only its own gates and a determinism check that rematerializes without running a verifier (`envloom.families.base.uses_common_gates`) |
| `reward_modes()`, `parse_results(dir) -> VerifierOutput` | Supported modes (first = default); reads `units.json` |
| `neighbors(spec) -> Sequence[Neighbor]`, `describe(spec)` | Variant-graph edges; human-readable text for reports |

Contexts provide [DEFAULT, Phase 1 contracts]: derived RNG (`ctx.rng(scope)` per
[09](09-reproducibility-and-caching.md)), logger, the raw `family_config`, a private `scratch_dir`, the
`SandboxBackend` for running repository code, and read-only local copies of onboarding outputs
(`repo(id)`, `repo_dir(id)`, `repo_image(id)`, `repo_asset(id, name)` with the artifact names in
`envloom.schemas.assets`). Contexts never expose the workspace's own paths: everything comes through `Storage`
([17 §2.1](17-extensibility-and-embedding.md#21-storage-semantics)). `BuildContext` adds `llm` (tier-enforced,
`None` when disabled), `existing_units(repo_id)` and `save_units(units)`; `MaterializeContext` and `GateContext` add
`units(ids)`; `GateContext.runner` is the Harbor runner when configured (oracle/nop gates can run the verifier
through the sandbox instead).

**Registration** [DEFAULT]: `envloom.families.registry.register_family(instance)`, or third-party packages expose a
zero-argument factory in the `envloom.families` entry-point group (`load_entry_point_families()`).

## 3. Verifier contract <a id="verifier-contract"></a> [DECIDED]

Every materialized task's verifier MUST write, in addition to Harbor's `/logs/verifier/reward.txt`:

`/logs/verifier/units.json`
```json
{
  "schema_version": 1,
  "reward_mode": "binary",
  "reward": 0.0,
  "units": [{"unit_id": "u-…", "outcome": "solved|unsolved|error", "evidence": {"tests_failed": ["…"], "rule": "tests|ast_equal|…"}}],
  "regressions": {"count": 2, "tests": ["…"]},
  "infra_error": false,
  "infra_error_kind": null,
  "signals": {"tests_modified": false},
  "timings": {"total_s": 41.2}
}
```
- The schema is `envloom.schemas.VerifierOutput` (JSON Schema: `schemas/verifier_output.schema.json`). `signals`
  carries non-scoring observations such as tamper indicators ([11 §2](11-quality-and-reports.md#anti-hacking)).
- `reward.txt` contains the reward for the task's **configured default mode**; `units.json` contains enough to
  recompute any other mode offline.
- `infra_error: true` when the verifier itself failed (timeout due to resource starvation, container error, crash
  outside agent code). The reward file then contains the configured `infra_error_reward` (default `0`) **but**
  consumers MUST treat the rollout as invalid ([D-18](00-vision-and-decisions.md#d-18)). Our adapters do this.
- `infra_error_kind` MUST be one of the fixed `InfraErrorKind` values ([02 §4.6](02-concepts-and-data-model.md)):
  `image_build`, `image_pull`, `sandbox_start`, `sandbox_lost`, `agent_timeout`, `verifier_timeout`,
  `verifier_crash`, `missing_output`, `resource_exhausted`, `network`, `provider_error`, `other`. Verifiers
  typically emit `verifier_timeout`, `verifier_crash` or `missing_output`.
- Verifier logic is deterministic; it never calls an LLM unless the family enables Tier 3 ([10](10-llm-usage-tiers.md)).
- `infra_error_kind` is one of `image_build`, `image_pull`, `sandbox_start`, `sandbox_lost`,
  `agent_timeout`, `verifier_timeout`, `verifier_crash`, `missing_output`, `resource_exhausted`,
  `network`, `provider_error`, `other` [DEFAULT]. Details go to `signals.infra_detail`
  (`envloom.materialize.verifier_kit.INFRA_ERROR_KINDS`).

## 3a. Task layout: one base image per repo, thin overlay per task <a id="task-layout"></a> [DEFAULT]

Thousands of variants must not mean thousands of repository copies or images, and some runtimes can
only start a fixed list of images and change files at start. Every family therefore materializes a
**thin overlay** on top of the **repo base image** that onboarding builds (`ctx.repo_image(repo_id)`):
the environment plus the clean fork at `/app` with visible tests only (hidden tests removed exactly as
`envloom.materialize.layout.ship_visible_tests` does), no `.git`, no bytecode.

```
tasks/<task_id>/
  instruction.md
  task.toml                    # [metadata]: envloom_task_format, family, repo_id, variant_id, unit_ids, knobs
  environment/
    Dockerfile                 # FROM <repo base image>; COPY overlay/ /app/; RUN rm -rf <deletions>
    overlay.json               # OverlayManifest (canonical, sorted)
    overlay/<path>             # whole replacement files relative to the repo root (never diffs)
  solution/solve.sh, solve.py  # oracle entry point; honors ENVLOOM_APP_DIR
  tests/
    Dockerfile                 # FROM <repo base image>; keep a pristine copy of /app; COPY . /tests/
    test.sh, verify.py         # verifier entry point; honors ENVLOOM_APP_DIR/TESTS_DIR/LOG_DIR/BASE_DIR
    verifier_kit.py            # stdlib-only helpers (copied verbatim)
    ...                        # family files (e.g. pristine tests incl. hidden ones, verifier config)
```

- `overlay.json` is `envloom.materialize.overlay.OverlayManifest`:
  `{schema_version, base_image, repo_asset_version, repo_root: "/app", files: [{path, sha256, mode}],
  delete: [paths]}`. Replacement files are whole files: a diff of a planted change would reveal the fix.
- Runtimes that cannot build images start the base image and run
  `python verifier_kit.py apply-overlay overlay.json overlay /app` (or call
  `verifier_kit.apply_overlay`), which checks every file's SHA-256.
- The common gates ([11 §1](11-quality-and-reports.md#gates)) emulate a container start without
  Harbor: they rebuild the base `/app` from the clean fork (hidden tests removed), apply the overlay,
  optionally run `solution/solve.py`, and run `tests/verify.py` through the `SandboxBackend`.

## 4. Composition rules

A composition rule maps per-unit success probabilities (from the difficulty model) and knob values to the task's
predicted reward distribution. Built-in rules:

| Rule | Task success | Used by | Prediction (before learned correction) |
|---|---|---|---|
| `all` | every unit solved and no regressions | bugfix (binary), PR review, reconstruction | `Π q_u` |
| `fraction` | reward = mean unit success | bugfix (fraction), detect, test-writing, docs audit | `E = mean q_u` (Poisson-binomial distribution) |
| `k_of_n` | at least k units | thresholded variants | Poisson-binomial tail |
| `opaque` | single unit = the task | imported | `q_task` |

The difficulty model adds a **learned correction** per rule (e.g. agents stop early on large sets, so `Π q_u`
overestimates for large n) — see [06](06-difficulty-model.md#composition). Families MAY define custom rules by
implementing `predict(qs, knobs) -> RewardDistribution` and its log-likelihood.

## 5. Knobs

- Each knob declares its type, range, default, and **direction** (does increasing it make tasks harder?). The
  direction lets the teacher search and lets the model enforce monotonicity ([06](06-difficulty-model.md#monotonicity)).
- Knob effects enter the difficulty model as additive shifts on unit logits (shared across repos, per family).
- String-valued knobs are ordinal in the order of the values of their `Literal` annotation in the knob schema,
  and the declared direction refers to that order (e.g. reconstruct `keep_tests_visible: all → partial → none`
  is `harder_up`) [DEFAULT]. The workspace reads the order from the schema when it builds the difficulty model's
  family metadata ([06 §8](06-difficulty-model.md)).
- Specs the teacher creates always spell out every knob of the schema, with defaults filled in; the teacher
  matches existing tasks whose specs omit defaults through the same normalization, so both spellings are one
  variant to it [DEFAULT] ([07 §10](07-teacher-sampler.md#implementation)).
- Cross-family knobs [DEFAULT names]: `hint_level` (0..k, harder_down), `stated_count` (bool, harder_down when
  true), `decoys` (int, harder_up — confounder units that must **not** be changed).

## 6. Constraints

`VariantConstraints`: `min_units`, `max_units`, `exclusivity_keys` (no two units may share a key; bugfix: one per
function), optional `required_mix` (e.g. at least one visible unit), `max_hidden_fraction`, and a
`compatible(units) -> bool` hook for family-specific checks. The teacher's subset search ([07](07-teacher-sampler.md#subset-search))
only proposes specs satisfying constraints; materialization re-checks them.

## 7. Families catalogue

| Family | Unit | Main knobs | Reward | Composition | LLM in reward | Status |
|---|---|---|---|---|---|---|
| `bugfix` (find & fix) | planted bug | n units, hidden fraction, stated_count, hint_level, decoys | binary / fraction | `all` / `fraction` | No | **v1** |
| `detect` (detection only) | planted bug | same as bugfix | precision/recall over structured findings (file, qualname, doc passage id) | `fraction` with false-positive penalty | No (structured output) | **v1 test-only** |
| `imported` | whole task | none | task's own | `opaque` | n/a | **v1** |
| `testwrite` (test-suite writing) | held-out mutant | module scope, mutant hardness, black-box (docs only) vs white-box, n mutants | kill fraction, gated on all tests passing on clean code and on a semantics-preserving rewrite (anti-overfitting to internals) | `fraction` | No | **v0.1** ([18](18-testwrite-family.md)) |
| `docsaudit` | planted doc error | n errors, decoy passages | structured matching on (passage id, claim) | `fraction` | No if output structured | [LATER] |
| `prreview` | regression hunk in a diff | diff size, benign hunks, n regressions | flag correct hunks, penalize false flags | `all`/`fraction` | No | [LATER] |
| `reconstruct` | removed function | n functions, docstring kept/removed, stub style, tests visible | hidden tests | `all` / `fraction` | No | **v0.1** ([19](19-reconstruct-family.md)) |
| `perfreg` | performance regression | n regressions, threshold | deterministic op counters (not wall time) | `all` | No | [LATER] |
| `repro` | bug report → failing test | report vagueness | test fails on buggy, passes on fixed | `all` | No | [LATER] |

Notes:
- "**Single hard bug**" = `bugfix` with n=1 chosen from hard units. "**Confounders**" = `decoys` knob. Neither is a family.
- `testwrite` reuses the mutant pool and killing-test data that `bugfix` already builds; "lines evaluated" style
  quality maps to *checked coverage*, for which mutation score is the practical proxy.

## 8. The `detect` family (v1, test-only)

Purpose: prove the core is family-agnostic with minimal new code. Reuses `bugfix` units. Instruction asks the agent
to write `findings.json` (`[{file, qualname, passage_id?}]`) without fixing. Verifier: unit solved iff a finding
matches its `(file, qualname)`; false positives counted; reward = F1 or precision-weighted recall [DEFAULT F1].
Shipped behind a flag (`families.detect.enabled: false` by default) until evaluated.

## 9. The `imported` family (v1)

`envloom import <harbor_dir_or_dataset>` registers external Harbor tasks as single-unit variants. Gates: build,
nop fails, oracle passes (if a solution exists), determinism. Difficulty: per-task discounted Beta
([06](06-difficulty-model.md#fallback)) with priors from any available metadata. No knobs.
