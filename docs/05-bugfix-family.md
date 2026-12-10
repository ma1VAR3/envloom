# 05 — The `bugfix` family (v1)

**Task:** an internal fork of a library has suffered a "bad merge": several behaviors regressed. The agent must
restore the **documented** behavior (docs and docstrings are the spec) without breaking anything else. Some
regressions are caught by the shipped (visible) tests; others are **hidden-only** — detectable only by tests the
agent never sees, and fair only because each one contradicts a verbatim doc passage ([D-17](00-vision-and-decisions.md#d-17)).

This family is the evolution of the prior take-home project (see [16](16-prior-work-and-archive.md)). The
design below keeps what worked there and fixes what did not.

## 1. Units: planted bugs

### 1.1 Unit sources

| Source | Tier ([10](10-llm-usage-tiers.md)) | Description | v1 |
|---|---|---|---|
| `ast_mutation` | 0 (+ Tier 1 naturalization) | `libcst` operators applied to one function | **yes** |
| `llm_authored` | 2 | An LLM writes a plausible regression in a given function, given the function, its tests' names and the relevant docs; passes the same gates | **yes, toggle** |
| `history_revert` | 0 | Re-introduce a real past bug by reverting a fix commit that still applies to the pinned version | [LATER] |

**Mutation operators** [DEFAULT set; extensible registry]: comparison/boolean operator swap; off-by-one on
boundaries/slices/ranges; constant change (incl. default argument values); negated condition; dropped branch
(`if` body removed) — produces *missing behavior*, empirically the hardest class; dropped statement; swapped
arguments; wrong exception type / swallowed exception; wrong return (e.g. returns input instead of transformed);
changed iteration order/early `break`; changed string formatting/escaping. Each operator has an ID recorded in
`unit.evidence.op` and a feature for the difficulty prior.

### 1.2 Unit gates (all deterministic unless noted)

1. **Applies and imports**: module compiles, package imports.
2. **Killed by ≥ 1 non-flaky test** in the full suite (visible ∪ hidden). Record the killing test set `K_u`.
3. **Not equivalent / not trivial**: killing tests fail for a behavioral reason, not import error or timeout
   (timeouts → reject; they make verification slow and noisy).
   **[DEFAULT]** At build time the per-test timeout is derived from the clean baseline run
   (`max(10 s, 5 × clean-suite time)`, capped at the verifier's 60 s), so looping mutants cost seconds, not a
   minute per test. A failing covering run that reaches the timeout counts as a timeout, not a kill.
4. **Observability class**: `visible` if `K_u ∩ visible ≠ ∅`, else `hidden`.
5. **Grounding (hidden units)** ([D-17](00-vision-and-decisions.md#d-17)): find a doc passage that the mutated
   behavior contradicts, as a **verbatim quote ≤ 300 chars** from the docs index (Sphinx/Markdown docs or
   docstrings incl. examples; changelogs excluded). Two LLM judges (Tier 1) must independently answer
   "contradicts" with the same quote span; the quote is then checked by exact string match against the index.
   No LLM ⇒ hidden units rejected unless `allow_ungrounded_hidden: true` (then flagged everywhere).
   Visible units are graded by visible tests; grounding is recorded if found but not required.
6. **Naturalization** (Tier 1, optional but default on): rewrite the mutated code so it does not carry mutation
   signatures (e.g. `x - 1 + 1`, odd constants, dead branches), in the style of the surrounding code. Accepted only
   if the **equivalence check** passes: the naturalized unit fails **exactly the same test set** as the raw
   mutant, and the clean code still passes. If rejected, keep the raw mutant (flag `naturalized: false`) or drop
   it, per config. Done once per unit at asset-build time ([D-23](00-vision-and-decisions.md#d-23)).
7. **Leak check**: the unit's patch contains no comments/identifiers hinting at the bug (`bug`, `regress`,
   `mutant`, `TODO fix`, operator names…).
8. **Exclusivity key** = enclosing function qualname: **at most one unit per function** per variant (patches never
   overlap; attribution is unambiguous).

### 1.3 Unit record (bugfix payload)

```
evidence: {
  candidate_id: str,                         # raw mutant id (m-…) or decoy id (d-…); resumability key
  op: str, source: "ast_mutation" | "rewrite",
  mutant: Mutant | absent,                   # raw libcst mutant (envloom.mutation.Mutant)
  edit: {file, qualname, line_start, line_end, clean, shipped},   # whole-function text, clean → shipped
  patch: str, fix_patch: str,                # unified diffs clean → buggy and back (inline)
  covering_tests: [...],
  killing_tests: {visible: [...], hidden: [...]},                  # bug units
  grounding: {passage_id, quote, source, kind, judges: [{model, verdict, passage_id, span}], verified} | null,
  naturalized: bool, equivalence: {passed: bool, failing_set_hash: str},
  clean_function_ast_hash: str, shipped_function_ast_hash: str,
  rewrites: [...]                            # decoy units
}
features: {op, observability, fn_loc, fn_complexity, fn_public, fn_callers, n_killing_visible, n_killing_hidden,
           doc_source, missing_behavior: bool, naturalized: bool, grounded: bool, probe_score?: float, repo_id}
```

[DEFAULT, Phase 1] Payloads are stored **inline** in `evidence` (build contexts persist units through
`ctx.save_units`, not files). A unit's edit is the full text of its function, so applying, partially
fixing and AST-comparing units never depends on line offsets of other units. Unit IDs hash
`{kind, file, qualname, clean, shipped}`; the repo asset version hashes the profile without
`status`/`holdout`/`timings` plus the onboarding tool version.

Asset-build limits [DEFAULT]: `assets.max_candidates_per_function: 6` raw mutants are tested per
function (sampled round-robin over operators with the derived RNG), at most
`assets.max_units_per_function: 3` are kept, one decoy per function (`assets.decoys: true`). A clean
baseline run excludes tests that fail on clean code. Infrastructure failures are not saved, so the
next build retries them. Grounding passages are the docs-index passages naming the function plus the
function's own docstring (`docstring:<file>::<qualname>`); the two judges must cite the same passage and
overlapping quotes (the shorter is kept) that occur verbatim.

**Decoys** [DEFAULT]: a decoy is a unit of kind `decoy` built from a semantics-preserving rewrite
(`envloom.mutation.semantic_rewrite`: `invert_if`, `mirror_compare`, else `rename_locals`) whose covering
tests all pass. A variant lists its decoy units in `unit_ids` and `knobs.decoys` must equal their count.
The verifier marks a decoy solved when its covering tests pass or its function is unchanged (shipped or
clean AST); breaking it also counts its failing tests as regressions.

### 1.4 Probe score (optional feature)

A one-turn LLM probe shows a model the buggy function plus the grounding excerpt and asks whether code and docs
disagree. In the prior project this flagged 96% of buggy functions with 8% false positives on clean code, AUROC
0.83 for predicting agent find-rate, at ~17× lower cost than agent rollouts. It **pre-localizes** the bug, so it
measures "recognizable once found", not "findable" — use only as a prior feature, never as a substitute for
rollouts. Off by default (Tier 1 cost); `features.probe: true` enables it.

## 2. Variant space

- **Units:** any subset satisfying constraints: `min_units: 1`, `max_units: 60` [DEFAULT], one per function,
  `max_hidden_fraction` configurable, optional `require_visible: ≥1` (gives the agent a foothold).
- **Interaction gate at materialization:** in the combined variant, each unit must remain **observable**: applying
  only that unit's fix turns at least one of its killing tests from fail to pass. Units masked by others are
  dropped from the spec (the spec is re-hashed) or the spec is rejected, per config [DEFAULT: drop and re-hash].
  Coverage data limits which tests need to run.
- **Named size presets** for reports and the offline ladder: `XS=1, S=3, M=6, L=12, XL=20, XXL=30, XXXL=40`
  [DEFAULT]. Online, the teacher composes any n.

### Knobs

| Knob | Values | Direction | Effect |
|---|---|---|---|
| `stated_count` | bool | harder when false | Instruction states the exact number of regressions. Separates "stopped early" from "could not find". |
| `hint_level` | 0–3 | harder at lower values | 0 none; 1 affected modules; 2 affected functions; 3 failing visible tests + doc passage ids for hidden units |
| `decoys` | 0–k | harder with more | Insert code that *looks* suspicious but matches the docs; editing a decoy's behavior counts as a regression. Decoys are units of kind `decoy` with outcome "untouched" = solved. Addresses the observed over-correction failure (an agent "fixing" correct code into an infinite loop). |
| `visible_ratio` | [LATER] | | Per-task visible test subset (v1 uses the per-repo split only) |

## 3. Materialized task layout (Harbor)

The generic overlay layout of [04 §3a](04-family-interface.md#task-layout) [DEFAULT]:

```
tasks/<task_id>/
  instruction.md            # ticket text (template + knobs); no unit info except what hints allow
  task.toml                 # schema 1.4; artifacts = ["/app/<package_dir>", "/app/<test dirs>"];
                            # separate no-network verifier; explicit cpus/memory/storage everywhere
  environment/Dockerfile    # FROM <repo base image>; COPY overlay/ /app/
  environment/overlay.json  # OverlayManifest
  environment/overlay/...   # whole buggy files (every file touched by a bug or decoy unit)
  tests/
    Dockerfile              # FROM <repo base image>; cp -a /app /opt/base_app; COPY . /tests/
    test.sh, verify.py, verifier_kit.py
    verifier_config.json    # units (ids, kind, file, qualname, killing/watch tests, clean and shipped
                            # function text), all test ids, reward settings, shipped visible tests and hashes
    pristine/<test files>   # pristine copies of every test file (hidden tests included)
  solution/solve.sh         # runs solve.py: applies fix.patch (combined fix of bug units; decoys stay)
  solution/fix.patch, solve.py, verifier_kit.py
```

`[agent]` network defaults to `public` because installed agents call their model API from inside the
container (`families.bugfix.agent.network_mode`) [DEFAULT]. `families.bugfix.environment.base_image`
overrides the base image reference (fixtures, custom images).

Instruction template [DEFAULT, derived from the prior project, see archive sample `bugfix3-xxxl-s1`]:
> *Ticket: behavior regressions in `<pkg>` after a bad merge.* … "Documented" means what `/app/docs/` and the
> docstrings (including examples) say; wherever the code disagrees, the code is wrong. The bundled tests are
> incomplete. Do not change public APIs. Do not edit or delete tests. Do not consult upstream copies of the library.
> Your fixes must live in `/app/<pkg>/`. {stated_count: "There are exactly N regressions."} {hints}

Variants of wording MAY be generated (Tier 1) for diversity, cached per `(template_version, seed_path)`.

## 4. Verifier (separate container, no network) [DECIDED behavior]

1. Copy **only** the agent's package directory (Harbor `artifacts`) into a fresh tree, **excluding**
   `__pycache__`, `*.pyc`, `*.so`, `*.pth`, `conftest.py`, `sitecustomize.py`, `usercustomize.py`.
2. Copy pristine hidden + visible tests (agent edits to tests are irrelevant).
3. Run `python -I -m pytest -q --noconftest -p no:cacheprovider -o pythonpath=. --timeout 60 --junitxml …` with an
   overall timeout. `-o pythonpath=.` is required: `-I` drops the working directory from `sys.path` (found in the
   S3 smoke test).
4. Per unit: **solved** iff all its killing tests pass **or** the enclosing function's AST equals the clean
   version (handles fixes that are correct but where a test still fails for another unit's reason).
5. **Regressions** = failing tests not explained by any unsolved unit's killing set (and not flaky).
6. Reward files: write `reward.txt` (default mode) **and** `reward.json` with named values
   `{"reward", "fraction", "regressions", "infra_error", "unit/<unit_id>"}` (spike S1/S2), plus `units.json`.
   Reward: `binary` = all units solved and zero regressions; `fraction` = solved/total minus a regression penalty
   [DEFAULT 0 penalty in fraction mode, configurable]; `vector` = per-unit outcomes + regressions.
7. **Infra errors:** pytest crash not attributable to agent code, verifier timeout while the container was
   resource-starved, missing junit output with a container-level error → `infra_error: true`
   ([D-18](00-vision-and-decisions.md#d-18)). Timeouts caused by agent code (e.g. infinite loop in a function)
   are **not** infra errors: per-test `--timeout 60` turns them into failures. The verifier records which.
8. Known residual risk: agent code executes at import time inside the verifier. Mitigations: no network, resource
   limits, read-only test copies, no secrets in the verifier environment ([11](11-quality-and-reports.md#anti-hacking)).

**Implementation notes [DEFAULT, Phase 1]** (`envloom.materialize.verifier_kit`):
- The graded tree is the verifier image's pristine copy of the base `/app` (`/opt/base_app`, taken at
  image build, before Harbor copies artifacts over `/app`) + `tests/pristine` + the agent's package
  directory (with the step-1 exclusions and symlinks dropped).
- pytest gets the test **files**, not node IDs: with node IDs, agent code that breaks an import makes
  pytest exit with a usage error ("found no collectors"), which would look like an infra error.
  Requested tests that are not reported (collection errors) count as failing.
- `addopts` is cleared and `--continue-on-collection-errors` is set. `--noconftest` is used only when the
  graded tree has no `conftest.py` (agent conftests are already stripped, so any remaining one is
  pristine and repositories that need fixtures keep working). `--timeout` is passed when
  `pytest-timeout` is installed in the image.
- Infra kinds: missing artifact → `missing_output`; overall pytest timeout → `verifier_timeout`;
  no junit, pytest internal/usage error, no tests collected or a grader crash → `verifier_crash`.
- `signals`: `stripped_files` (conftest/sitecustomize/.pth found in the artifact), `tests_modified` and
  `tests_modified_files` (agent's visible tests vs. shipped hashes; `/app/<test dirs>` are artifacts
  for this reason only).
- `reward.txt` holds the default-mode reward; `vector` mode writes the fraction there.
- Build-time test runs use the same code (`verifier_kit.run_batch` inside the sandbox), batching all
  candidates of one function into one sandbox call.

## 5. Family-specific gates at materialization

Common gates ([11](11-quality-and-reports.md#gates)) plus: oracle (combined fix) → reward 1; nop → reward 0 and
every unit `unsolved`; per-unit observability (§2); **partial oracle** (apply all fixes except one random unit) →
exactly that unit unsolved; leak scan of instruction, environment and visible tree for unit ids, `bugs`,
fix patches, mutation markers; determinism (verifier run twice on nop and oracle gives identical units.json).

Implemented [DEFAULT, Phase 1] as `unit_nop` (bug units unsolved, decoys solved), `partial_oracle` (the
left-out unit is chosen with `rng("gates", variant_id, "partial_oracle")`) and `bugfix_leak` (no hidden
test definitions or clean function text in the agent's `/app`). The per-unit observability check runs
during materialization: one sandbox batch runs the union of killing tests on the combined variant and,
per unit, its killing tests with every other unit applied; units whose fix flips none of their killing
tests are masked and dropped (re-derived spec, note in `MaterializeResult.notes`) or the spec is
rejected (`interaction.on_masked: reject`).

## 6. Lessons carried over from the prior project

- Grounding audit is essential (9/24 hidden bugs unfair before it).
- Naturalization made the same bugs much harder (hidden find rate ~80% → ~45% on one library at XXL) — so
  **difficulty must be measured after naturalization**; never reuse pre-naturalization calibration.
- Missing-behavior bugs (dropped branches) were the hardest class → explicit feature.
- Passing large-rung runs took 45–91 agent steps → set rollout step caps generously for calibration of large
  variants; prefer smaller n for weak students.
- Verifier timeouts under load corrupted results → infra-error classification + generous verifier timeouts +
  resource reservations.
- Even a frontier model (Sonnet 5.5 in Claude Code) had pass@3 = 0 on 22 of 32 tasks → headroom exists; weak
  students will need XS/S and hints.
- Easy-first ordering was only tried on one library → the teacher now decides ordering for all.
- Repo2RLEnv dropped synthetic AST bugs as "unrealistic" → our answers: naturalization with equivalence proof,
  LLM-authored units, history reversion [LATER], and measured realism (report fraction naturalized, op mix).

## 7. Later [LATER]

History-revert units; cross-function units (a regression spanning two functions with a shared exclusivity key);
symptom-only bug reports as an instruction knob (the archive's `f2b` family explored this); per-task visible
ratio; unit "interaction" knobs (deliberately interacting bugs).
