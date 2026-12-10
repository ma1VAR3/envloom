# 03 — Repository onboarding

Onboarding turns a repository reference into a validated `RepoProfile` ([02](02-concepts-and-data-model.md#41-repoprofile))
plus a base environment and indices that every family reuses. It is model-independent and runs once per repo
version. Commands accept many repos and process them in parallel ([D-12](00-vision-and-decisions.md#d-12)).

Why this step matters: environment setup is the main scaling bottleneck for repo-based task generation (SetupBench
reports 39–57% success for an agent setting up repos; the prior project spent ~1–1.5 hours of builder-agent
time per library, mostly here). A feasibility report lets users reject unsuitable repos cheaply.

## 1. Input

```
envloom onboard <ref> [<ref> ...] | --file repos.txt [--visibility public|private]
<ref> := git URL[@tag|@commit] | pypi:<name>==<version> | local path | archive | curated:<name>
```
Pinned versions are REQUIRED for reproducibility; unpinned refs are resolved to a commit/sdist hash and recorded.
A workspace may hold 0 to hundreds of repos ([D-31](00-vision-and-decisions.md#d-31)). Private git repos use
credentials from the environment or the system git credential helper; envloom never stores credentials.
`curated:<name>` picks from the curated registry of pre-vetted public repos shipped with envloom
(`envloom repos curated list`). Visibility defaults to `public` for curated and PyPI refs and must be stated for
others. It changes defaults: renaming off and license gating relaxed for private repos.

**Family eligibility** is computed from the profile and stored on it (`eligible_families`). Examples:
hidden-only bugfix units need `api_doc_coverage` above the threshold; `testwrite` and `reconstruct` need enough
non-flaky tests covering the target functions. The teacher uses it to adapt the family mix
([D-32](00-vision-and-decisions.md#d-32)).

## 2. Pipeline (each step is an idempotent, cached job)

1. **Fetch** pristine source (prefer the tagged git tree; sdists may omit tests/docs). Record archive SHA-256.
2. **License check.** Detect SPDX license (LICENSE files + metadata). Permissive (MIT, BSD-2/3, Apache-2.0, ISC,
   PSF, …) → ok. Copyleft/unknown → `review` (vendors may not be able to sell derived data). License files are
   carried into every task and export.
3. **Environment build.** Produce a Dockerfile installing the package and its test dependencies **from pinned
   wheels**, so the verifier and agent containers run **offline**.
   - Default: deterministic heuristics (pyproject/setup.cfg/tox.ini/noxfile/requirements*-test*).
   - Optional Tier-1 LLM helper ([10](10-llm-usage-tiers.md)) proposes setup commands when heuristics fail;
     accepted **only** if the test suite then runs green (deterministic check).
   - Record base image digest and a lock of all installed versions.
   - [DEFAULT, Phase 1] Two images. The **env image** (`repos/<id>/env/Dockerfile`, build context
     `repos/<id>/fork/`) holds the pinned Python base, the build backend and the dependencies; the package itself
     is uninstalled so tests import the copied tree (installed editable, offline, per run). The **repo base image**
     (`repos/<id>/base/Dockerfile` = `FROM <env image tag>`, build context `repos/<id>/base/context/`) adds the
     clean renamed fork at `/app` (`WORKDIR /app`) with **visible tests only** (hidden test functions removed, files
     with only hidden tests deleted), no VCS data, no bytecode (`PYTHONDONTWRITEBYTECODE=1`, caches deleted), and
     an offline editable install pointing at `/app`. Both tags are content-addressed and recorded in
     `profile.env`; `envloom.onboarding.ensure_repo_image` rebuilds them from storage. Task images are
     `FROM <repo base image>` plus an overlay, and verifiers start from it too, so the library must exist **only**
     under `/app`: onboarding checks in the built image that every import name resolves under `/app/` and that
     no copy exists in site-packages (hard feasibility check `repo_image`).
   - [DEFAULT] The fork holds regular files only, because storage cannot represent symlinks. A symlink to a
     regular file inside the tree becomes a copy of that file. Links to directories, links that point outside
     the tree and dangling links are dropped (listed with the removed provenance files). Without this, the
     stored fork hashes differently from the built one and `ensure_env_image` rejects every rebuild.
   - [DEFAULT] The repo base image build can write files under `/app` that the fork lacks, such as an
     install-time `_version.py`. Onboarding records every file under `/app` that differs from the build
     context in `repos/<id>/base/generated.json` (`{path: base64}`, at most 200 files and 1 MB). Gate
     emulation adds them to the emulated `/app`. The artifact is `base_generated`, and it is outside the repo
     asset version, which already covers the image tag.
4. **Test inventory.** Collect test IDs (`pytest --collect-only -q`); run the full suite **N = 5** times
   [DEFAULT] with randomized order where supported; tests that ever fail on clean code are **flaky** and excluded
   from all gating and verification. Record per-test runtime.
5. **Coverage map.** Run the suite once with `coverage.py` dynamic contexts per test → mapping test ↔ lines ↔
   functions. Used for unit gating, visible/hidden classification, and for limiting which tests a gate must run.
6. **Function index.** Parse with `libcst`: qualname, file, span, signature, public/private, size (LOC, cyclomatic
   complexity), call graph degree (cheap static approximation), covered-by-tests count.
7. **Docs index.** Extract documentation passages with stable IDs: Sphinx/MkDocs/Markdown pages, README,
   changelog (excluded from grounding by default — changelogs describe history, not the spec), docstrings.
   Passage = ≤ ~1,500 chars with source path + offsets. Compute `api_doc_coverage` = fraction of public functions
   whose names appear in at least one non-docstring doc passage.
8. **Rename to fork namespace** ([D-24](00-vision-and-decisions.md#d-24)): `libcst` rename of package/imports in
   source, tests and docs; fresh git history (single initial commit); remove upstream metadata that reveals
   provenance where it does not affect licensing (license notices are kept). Re-run the test suite after renaming:
   it MUST pass identically (excluding flaky).
9. **Visible/hidden test split.** Seeded, stratified by test module, ratio **0.5** [DEFAULT], drawn over
   **test definitions** [DEFAULT, Phase 1]: all node IDs of one test function (parametrized cases, copies inherited
   by subclasses in the same file, and overrides of it in such subclasses) are visible or hidden together, so
   hidden tests can be removed from source.
   Tests whose definition cannot be located statically (doctests, generated or cross-module inherited tests) are
   always visible. Visible tests ship
   with tasks; hidden tests exist only in the verifier container. One split per repo version (shared by all tasks)
   so hidden tests never leak through other tasks. Recorded in the profile.
10. **Feasibility scoring** (below) and **report**.

**Artifacts for families** [DEFAULT]: steps 4–9 write `repos/<repo_id>/indices/` in `Storage`: `function_index.json`
(`envloom.schemas.FunctionIndex`), `coverage_map.json` (`envloom.schemas.CoverageMap`), `tests_all.txt`,
`tests_visible.txt`, `tests_hidden.txt` (sorted pytest node IDs, flaky excluded) and `docs_index.jsonl`. Keys are
listed in `envloom.schemas.assets.ONBOARDING_ARTIFACTS`; families read them via `ctx.repo_asset(...)`.

## 3. Feasibility checks [DEFAULT thresholds; configurable]

| Check | Threshold | Why |
|---|---|---|
| License permissive | yes (else review) | Downstream use/sale |
| Installs offline in container | must pass | Hermetic verifier |
| Clean suite pass rate (excl. flaky) | ≥ 99% | Unreliable suites produce false rewards |
| Flaky fraction | ≤ 5% | High flakiness signals environment dependence |
| Full suite runtime in container | ≤ 600 s; hidden subset ≤ 180 s | Verifier cost per rollout |
| Test count | ≥ 300 | Enough killing tests for many units and a meaningful hidden set |
| Line coverage | ≥ 70% | Units need tests that detect them |
| Prose docs present and `api_doc_coverage` | ≥ 0.4 | Hidden-only units need doc grounding ([D-17](00-vision-and-decisions.md#d-17)) |
| Size | 2k–60k LOC (soft) | Too small → few units; too large → slow env and long rollouts |
| Network needed by tests | none (else exclude those tests) | Offline verification |
| Memorization risk (popularity proxy: downloads/stars) | recorded, not gating | Reported so users can balance |

`feasibility.score` is a weighted combination; `recommendation` is `accept` if all hard checks pass and score ≥
threshold, `review` if soft checks fail, `reject` otherwise. The **user** makes the final call
(`envloom accept|reject <repo>`); the tool never auto-accepts unless `onboarding.auto_accept: true`.

## 4. Holdout marking

`envloom holdout <repo...>` (or config `teacher.holdout_repos`) marks repos as **held out**: they are onboarded
and asset-built but never used for training proposals; they feed the overfitting detector
([07](07-teacher-sampler.md#overfitting-detector)) and test splits in exports. Default: 20% of accepted repos,
at least 1, chosen by seed if the user does not specify [DEFAULT].

## 5. Onboarding report (per repo)

Markdown + JSON: source/license, environment (image digest, install log summary), test stats (count, runtime,
flaky list), coverage summary, docs summary (sources, passages, api_doc_coverage), function stats, feasibility
table with pass/fail per check, recommendation, timings, and estimated capacity (rough count of candidate units
per family). A multi-repo summary table is produced when several repos are onboarded together.

## 6. Failure handling

Every step records success/failure with logs. A failed step marks the repo `failed` with the reason; re-running
`onboard` resumes from the first failed step (cached outputs are reused). Partial failures never corrupt the
catalog (writes happen at the end of each step, atomically).

## 6a. Phase 1 implementation notes [DEFAULT]

Implemented in `envloom.onboarding` (`onboard_repo(ref, *, storage, catalog, sandbox, config, visibility, ...)`).
Choices made where this spec was silent:

- **Step order.** fetch → license → rename → environment → suite runs on the fork → upstream baseline run →
  split → repo base image → indices → feasibility. Renaming comes *before* the environment so every index and
  image describes the fork that tasks ship; one upstream run (same image) then checks that renaming changed no
  outcome. Tests that pass upstream but fail after renaming are excluded; the hard check `rename_equivalent`
  allows at most 1% of tests (min 1).
- **Caching / resume.** Expensive steps write `repos/<id>/steps/<step>.json` = `{key, output}` keyed by the hash of
  their inputs (source/fork tree hashes, Dockerfiles, image tags, seed, `ONBOARDING_VERSION`). Re-running with the
  same inputs reuses them and reproduces IDs and artifacts byte for byte; `source.retrieved_at` is kept from the
  first onboarding of identical content.
- **Sources.** `SourceRef.url` is credential-free (`scrub_url`); local paths and archives are recorded as
  `local:<dirname>` / `archive:<name>` with `ref = sha256:<tree hash>` (no host paths in IDs). `archive_sha256`
  is the SHA-256 of a normalized tar of the tree (sorted members, zeroed mtimes/owners, modes 0644/0755). Private
  HTTPS remotes take a token from `$ENVLOOM_GIT_TOKEN`, passed to git through `GIT_CONFIG_*` environment variables
  (never argv, never `.git/config`); otherwise the system credential helper/SSH agent applies.
- **Test runs.** `pytest` runs inside the sandbox through a small runner script and plugin copied next to the tree
  (`.envloom/`): per-test outcomes as JSONL (partial results survive timeouts), coverage.py dynamic contexts set to
  node IDs, a per-test timeout of 120 s (SIGALRM), `--continue-on-collection-errors`, and one retry without the
  repo's `addopts` on a pytest usage error. Run 1 is the coverage run; runs 2..N shuffle module order with
  `rng(seed, "onboard", repo_id, "rerun", i)`. Tests failing in every run or skipped in every run are excluded.
- **Environment candidates.** full (extras + dependency groups + requirement files + tox deps) → extras → bare;
  the first that builds wins. The Tier-1 LLM helper may only add requirement specifiers (validated, never
  commands) and runs only when every candidate fails.
- **Renaming.** Import packages become `acme_<name>` (leading `py`/`python` and trailing `py` stripped); the
  distribution name becomes the namespace. Bare string literals equal to the package name are not rewritten.
- **Feasibility.** Hard: installs offline, clean pass rate, flaky fraction, suite runtime, repo image (built and
  source only under `/app`), rename equivalence. Soft (→ review): license (report-only for private repos), test
  count, line coverage, `api_doc_coverage`, hidden-subset runtime, size. Score = weighted share of passed checks.
  `api_doc_coverage` counts public functions *and methods* against prose docs in the tree; it understates
  documentation of autodoc-heavy projects (see [P1 results](spikes/P1-onboarding-results.md)) and should be
  revisited before Phase 2.
- **Docs index.** One `envloom.schemas.DocPassage` per JSONL line; prose passages carry exact character offsets;
  headings stay with the content that follows them.
- **Curated registry.** `src/envloom/onboarding/curated.yaml` (≥ 10 repos pinned to commit SHAs);
  `list_curated()`, `get_curated(name)`, refs `curated:<name>`.

## 7. Later [LATER]

- Agentic environment setup with broader ecosystem coverage (system libraries, C extensions).
- Non-pytest runners (unittest-only, nose), monorepos, multi-package repos.
- Other languages (behind the same interfaces: fetch, env, test runner, coverage, function index, docs index).
- Applications/services (not only libraries).
