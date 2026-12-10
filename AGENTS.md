# AGENTS.md — onboarding for agents (and humans) working on envloom

> **Mandatory reading before any work:** this file **and** [`docs/README.md`](docs/README.md).
> This file covers *how we work*; `docs/README.md` covers *what we are building* and indexes the detailed specs.
> Then read only the spec documents relevant to your task (§3). Do not start coding before both are read.

Many agents work on this repository in parallel, each starting with an empty context. These rules let your work
fit with everyone else's without talking to them. If something here conflicts with the spec, the spec's decision
log ([`docs/00-vision-and-decisions.md`](docs/00-vision-and-decisions.md)) wins for *product* questions and this
file wins for *process* questions. Flag the conflict in your PR.

---

## 1. What envloom is, in five lines

envloom is an open-source (Apache-2.0) Python tool that turns real Python repositories into validated,
deterministic **Harbor-format RL environments** for software-engineering agents and **creates and selects them
during training** at the current policy's learning frontier. Repos are onboarded into pools of **units** (e.g.
planted bugs). **Task families** compose units plus **knobs** into variants. A unit-level **difficulty model**
(IRT, one ability per checkpoint) learns from the trainer's rollouts. A **teacher** (Bayesian bandit) proposes
tasks. Trainers integrate through `TaskSource` + `report()`.

**Current phase:** Phase 1, foundations, onboarding, families ([roadmap](docs/14-roadmap.md)). `src/` holds the
data models, config, ID/seed utilities and the Protocols every Phase 1 stream codes against (`storage`, `catalog`,
`sandbox`, `jobs`, `events`, `mutation`, family contexts). Shared test fixture: `tests/fixtures/repos/minilib`.

## 2. Repository map

```
AGENTS.md                 ← you are here (process, conventions)
README.md                 ← public overview
CONTRIBUTING.md           ← human contributor guide + release process
CHANGELOG.md              ← Keep a Changelog; add user-visible changes under [Unreleased]
pyproject.toml            ← packaging, deps, ruff/mypy/pytest/coverage config (single source of tool config)
uv.lock                   ← locked dependencies (commit it; update via `uv lock`)
docs/                     ← the specification (source of truth for design)
  README.md               ← spec index + one-paragraph summary (MANDATORY)
  00-…16-*.md             ← detailed specs (read as needed, see §3)
  spikes/                 ← short investigation notes (Phase 0 spikes S1–S3)
src/envloom/              ← the package (src layout); layout in docs/01-architecture.md §4
  errors.py, ids.py, seeding.py   ← exceptions, content IDs, derived RNGs (use these, don't reinvent)
  schemas/                ← pydantic models of every persisted/API object (docs/02 §4)
  config/                 ← config models + YAML layering (docs/12)
  families/               ← Family protocol, composition rules, registry; concrete families in subpackages
  difficulty/ teacher/ session/ workspace/ llm/ runner/   ← Protocol stubs, implemented phase by phase
schemas/                  ← generated JSON Schemas; regenerate with `uv run envloom schemas export`
tests/                    ← pytest; mirrors src/envloom/ structure
.github/                  ← CI, release, templates, CODEOWNERS, dependabot
archive/                  ← prior take-home project. LOCAL ONLY, git-ignored, READ-ONLY reference
```

`archive/` is never committed, never imported, and never edited. Read it for lessons and reference code (see
[`docs/16-prior-work-and-archive.md`](docs/16-prior-work-and-archive.md) §2). Re-implement anything you need
cleanly in `src/` against the spec. It may not exist in other clones; do not depend on it.

## 3. Which spec documents to read for your task

| If you work on… | Read |
|---|---|
| Anything | `docs/README.md`, `docs/00-vision-and-decisions.md` (decision log), `docs/02-concepts-and-data-model.md` (schemas, IDs) |
| Package structure, dependencies, concurrency | `docs/01-architecture.md` |
| Onboarding repos | `docs/03-repo-onboarding.md` |
| Task families / plugins / verifiers | `docs/04-family-interface.md`, `docs/05-bugfix-family.md`, `docs/11-quality-and-reports.md` |
| Difficulty model | `docs/06-difficulty-model.md`, `docs/13-evaluation-plan.md` (simulator) |
| Teacher / sessions | `docs/07-teacher-sampler.md`, `docs/08-api-and-integrations.md` |
| API, CLI, adapters, export | `docs/08-api-and-integrations.md`, `docs/12-config-reference.md` |
| Seeds, caching, determinism | `docs/09-reproducibility-and-caching.md` (applies to *all* code) |
| Anything calling an LLM | `docs/10-llm-usage-tiers.md` |
| Storage, catalog, sandbox, jobs, events, inference providers, batch mode, repo sources, goals | `docs/17-extensibility-and-embedding.md` |
| Test-writing / reconstruction families | `docs/18-testwrite-family.md`, `docs/19-reconstruct-family.md` (+ `docs/04`) |
| Planning, scope | `docs/14-roadmap.md`, `docs/15-open-questions-and-risks.md` |

Spec status tags: **[DECIDED]** do not change without updating the decision log; **[DEFAULT]** you may refine
it but record why in the PR and update the spec; **[OPEN]** do not settle silently, see below; **[LATER]** out of
scope, do not build, but don't block it either.

**When the spec is silent or ambiguous:** choose the simplest option consistent with the decision log, write it
down in the relevant spec doc (tag it [DEFAULT]) in the same PR, and call it out in the PR description. If the
choice is product-level (changes behavior users see, or contradicts a [DECIDED] item), stop and ask the
maintainer via the issue/PR instead of guessing.

## 4. Setup and commands

Requirements: Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), Git. Docker only for `docker`-marked tests.

```bash
uv sync                               # install runtime + dev deps into .venv (uses uv.lock)
uv run pre-commit install             # once per clone
uv run ruff format .                  # format
uv run ruff check . --fix             # lint
uv run mypy                           # strict type-check of src/ and tests/
uv run pytest                         # fast suite (excludes docker/network/llm/slow markers)
uv run pytest -m "docker"             # opt-in suites; never run `-m llm` without explicit approval (costs money)
uv run pytest --cov                   # with coverage
uv run envloom --help                 # CLI
uv build                              # sdist + wheel (version from git tags via hatch-vcs)
```

Adding a dependency: `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (dev). Prefer the standard library and the
stack in `docs/01-architecture.md` §5. Heavy or optional integrations go into **extras**
(`[project.optional-dependencies]`, e.g. `skyrl`, `http`), imported lazily. Justify every new runtime dependency
in the PR. Always commit the updated `uv.lock`.

## 5. Code style and engineering rules

**Language and typing**
- Python ≥ 3.11 syntax (`X | None`, `match`, `typing.Self`). Every function is fully type-annotated. `mypy --strict`
  must pass; avoid `Any` and `# type: ignore` (if unavoidable, use a specific error code plus a reason comment).
- Data that is persisted, configured or crosses an API boundary is a **pydantic v2 model** carrying a
  `schema_version` where the spec says so. Interfaces are `typing.Protocol`s. Internal value types can be frozen
  `dataclass(slots=True)`.
- Formatting and linting: ruff (config in `pyproject.toml`, line length 100). Do not hand-format against it.
- Docstrings: Google style on every public module member (ruff `D` rules enforce it). Explain *why* in comments,
  not *what*.

**Structure**
- Follow the package layout in `docs/01-architecture.md` §4. **Dependency rule:** core packages (`workspace`,
  `difficulty`, `teacher`, `session`, `materialize`, `gates`, `export`, `reports`) never import from a specific
  family (`envloom.families.<name>`). Families depend on core, never the reverse.
- **Infrastructure only through interfaces** (`docs/17`): workspace files via `Storage`, metadata via `Catalog`,
  containers via `SandboxBackend`, long work as jobs via `JobExecutor`, observability via the event bus and
  `EventSink`s, model calls via `envloom.llm`. Never open workspace paths directly, never write raw SQL outside
  the catalog package, never shell out to `docker` outside the sandbox package.
- **No vendor-specific code** in envloom (no hard-coded cloud, database or inference vendor beyond the generic
  in-tree implementations). Vendor integrations are plugins in separate packages.
- **No global mutable state:** many workspaces and sessions must coexist in one process. Configuration flows
  through explicit objects; module-level registries are read-only after start-up.
- Absolute imports only (`from envloom.x import y`). No wildcard imports. Keep public API re-exports in
  `envloom/__init__.py` deliberate and small.
- The CLI is a thin layer over the Python API. Every command calls a library function; no logic lives in `cli.py`.
- Raise exceptions from a project hierarchy rooted at `envloom.errors.EnvloomError` (create it when first needed),
  with actionable messages. Never swallow exceptions silently.
- No `print` in library code; use `logging.getLogger(__name__)`. User-facing output goes through the CLI.
- Paths: `pathlib.Path`, never string concatenation. Subprocesses: argument lists (no `shell=True`), explicit
  `timeout`, captured output, checked return codes.
- File writes that other processes read: atomic (write temp file, fsync, rename).

**Determinism (applies to all code, see `docs/09-reproducibility-and-caching.md`)**
- Never use the global `random`, `numpy.random` global state, `hash()` of strings, or time-dependent values in
  anything that produces artifacts or decisions. Use the derived-seed RNG (`seed(scope…)`) from the spec.
- Iterate in sorted order when order affects output. Canonical JSON (sorted keys) for anything hashed.
- No timestamps, absolute host paths, usernames or hostnames inside generated task files or IDs.

**LLM calls, cost and network**
- All LLM calls go through `envloom.llm` (record/replay cache, tier enforcement). Never call a provider SDK
  directly from other modules.
- Code that can spend money (LLM calls, calibration rollouts) must respect configured budgets and support dry-run
  cost estimation.
- No network access at import time or in default tests.

**Security**
- Never commit secrets. API keys come from environment variables named in config. Locally they live in a
  git-ignored `.env` (template `.env.example`) loaded with `uv run --env-file .env …`; never read `.env` from code. Never write keys into task
  directories, Docker images, logs, event logs or exports.
- Treat repository contents and agent outputs as untrusted: no `eval`/`exec` on them, run them only in
  containers, and never in the tool's own process.

## 6. Naming conventions

| Thing | Convention | Example |
|---|---|---|
| Modules / packages | `snake_case`, short nouns | `envloom/difficulty/inference.py` |
| Classes | `PascalCase` | `VariantSpec`, `TaskSource` |
| Functions, methods, variables | `snake_case`, verbs for functions | `build_assets()`, `policy_version` |
| Constants | `UPPER_SNAKE_CASE` | `DEFAULT_BAND` |
| Private helpers | leading underscore | `_canonical_json()` |
| Protocols | noun naming the role | `Family`, `Gate`, `CompositionRule` |
| Config keys, event types, JSON fields | `snake_case` | `group_size`, `policy_advanced` |
| IDs | prefixes from spec `docs/02` §2 | `r-…`, `u-…`, `vs-…`, `t-…`, `s-…`, `p-…` |
| Family names | lowercase single word | `bugfix`, `detect`, `testwrite` |
| CLI commands | lowercase words, subcommands | `envloom assets build` |
| Tests | `tests/<mirrors src path>/test_<module>.py`, functions `test_<behavior>` | `tests/difficulty/test_inference.py::test_refit_recovers_theta` |
| Branches | `<type>/<short-kebab-description>` | `feat/teacher-novelty-tiers` |

Use the spec's vocabulary exactly (unit, variant spec, task, knob, policy version, session, packet, teacher,
band). Do not invent synonyms.

## 7. Testing

- Every behavior change comes with tests. Bug fixes start with a failing test.
- Layout mirrors `src/envloom/`. Shared fixtures go in `tests/conftest.py` or `tests/<pkg>/conftest.py`. Test data
  goes in `tests/fixtures/` (small. Generate larger data in tests).
- Markers (declared in `pyproject.toml`): `slow`, `docker`, `network`, `llm`. The default run excludes all four,
  so it must stay fast (< 1–2 min) and offline. Tests that would call an LLM use the **replay cache** or a fake
  client. `llm`-marked tests run only with explicit maintainer approval.
- Determinism tests are first-class: same seed ⇒ identical IDs/bytes. Event-log replay reproduces decisions.
- Statistical code (difficulty model, teacher) is tested against simulated ground truth (`envloom.sim`) with fixed
  seeds and tolerances, not just "runs without error".
- Warnings are errors in tests (`filterwarnings = error`). Fix the cause; don't silence it globally.
- Coverage: aim for ≥ 85% on new core modules; do not game it.

## 8. Git workflow: branching, commits, pushing

**Branching**
- `main` is always releasable and protected. **Never commit directly to `main`.** Never force-push `main`.
- One task = one branch = one PR: `<type>/<short-description>` from an up-to-date `main`.
- Parallel agents: work in separate branches, ideally separate `git worktree`s. Never commit to another
  agent's branch. Keep your change inside the scope of your issue. If you must touch shared files (e.g.
  `pyproject.toml`, `envloom/__init__.py`, `docs/00-*`), keep those edits minimal and mention them in the PR.
- Rebase on `main` before opening and before merging (`git fetch && git rebase origin/main`); resolve conflicts
  locally. Do not merge `main` into feature branches.

**Commits** follow [Conventional Commits](https://www.conventionalcommits.org/):
```
<type>(<scope>): <imperative summary, ≤ 72 chars>

<body: what and why, wrapped at 100; reference spec sections/decisions, e.g. "Implements docs/06 §3 (D-07).">

Refs #<issue>
```
Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`. Scopes are package names
(`onboarding`, `difficulty`, `teacher`, `bugfix`, `cli`, …) or `spec` for docs/ design changes.
- Small, logically atomic commits. Each commit should pass lint and tests.
- Never commit: `archive/`, secrets/`.env`, workspaces (`ws/`), generated `_version.py`, large binaries
  (> 500 KB), notebooks with outputs.
- AI agents: include the co-author/attribution trailer your harness requires.

**Pushing and PRs**
- Push only your feature branch. Open a PR with the template filled in, linking the issue and the spec sections.
- CI must be green. Address review comments with new commits (no force-push after review starts, unless asked).
  Maintainers squash-merge, so the PR title must itself be a valid Conventional Commit message.
- Do not push tags, create releases, or publish packages. Releases are maintainer-only (see `CONTRIBUTING.md`).

## 9. CI/CD

- **CI** (`.github/workflows/ci.yml`, on PRs and pushes to `main`): `ruff format --check`, `ruff check`, `mypy`,
  `pytest` with coverage on Python 3.11–3.14, `uv build` plus `twine check`. Mirror it locally before pushing (§4).
- **Release** (`.github/workflows/release.yml`): on `v*` tags, builds and publishes to PyPI via Trusted
  Publishing, then creates a GitHub release. Manual dispatch publishes to TestPyPI. Do not modify release
  workflows without maintainer approval.
- **Dependabot** opens weekly grouped updates for GitHub Actions and uv dependencies.
- Versions come from git tags (hatch-vcs). Never hard-code a version string.

## 10. Documentation hygiene

- Behavior or interface changes update the relevant spec doc in the **same PR**. If the code and the spec
  disagree, one of them is a bug.
- Changing a [DECIDED] item: edit its entry in `docs/00-vision-and-decisions.md` first (decision, why,
  consequences), then the dependent docs. Never silently diverge.
- New open questions go to `docs/15-open-questions-and-risks.md` with an ID (`Q-NN`).
- Spike results (investigations) go to `docs/spikes/<id>-<topic>.md` with date, sources and a recommendation.
- User-visible changes get a `CHANGELOG.md` line under **[Unreleased]**.
- External facts (versions, prices, APIs) must carry a date and source. Mark them "(verify)" if you could not
  confirm them.

## 11. Definition of done

- [ ] Read `AGENTS.md` + `docs/README.md` + the task's spec docs
- [ ] Implementation matches the spec (or the spec is updated in the same PR, with reasoning)
- [ ] Types, docstrings, tests (including determinism where relevant)
- [ ] `ruff format --check`, `ruff check`, `mypy`, `pytest` all pass locally
- [ ] No secrets, no `archive/` content, no network or paid calls in default tests
- [ ] CHANGELOG and docs updated. PR template filled. Conventional Commit PR title.

## 12. Quick reference: key files

| File | Why it matters |
|---|---|
| `docs/README.md` | Spec index and summary (mandatory) |
| `docs/00-vision-and-decisions.md` | Decision log `D-01…`: the authority for design choices |
| `docs/02-concepts-and-data-model.md` | Schemas and ID formats you must implement exactly |
| `docs/04-family-interface.md` | Plugin contract and `units.json` verifier contract |
| `docs/09-reproducibility-and-caching.md` | Seeding and determinism rules for all code |
| `docs/12-config-reference.md` | Config keys and defaults |
| `docs/14-roadmap.md` | Phase deliverables and exit criteria |
| `pyproject.toml` | Dependencies and all tool configuration |
| `.github/workflows/ci.yml` | What must pass |
