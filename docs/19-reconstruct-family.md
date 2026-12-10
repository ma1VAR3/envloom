# 19 — The `reconstruct` family (v0.1)

**Task:** some functions of the repository have had their bodies removed. Re-implement them so that the
repository's own behavior is restored, using the surrounding code, call sites, docstrings, tests and any docs.
This teaches a model *how this codebase works* (its conventions, internal APIs and invariants), which makes it the
main family for the `codebase_specialization` goal ([17 §4](17-extensibility-and-embedding.md#4-goals-and-family-mix)).
It needs no prose docs and works on private code. Decision: [D-35](00-vision-and-decisions.md#d-35).

Prior work: R2E ("implement a documented function against differential tests"), SWE-flow and codemidas
("rebuild a removed feature from its behavioral contract"), NL2Repo-Bench ([16](16-prior-work-and-archive.md)).
envloom's contribution is the unit/knob/difficulty machinery on top: many variants per repo, calibrated to the
current policy.

## 1. Units: removable functions

- A unit is a **function or method** whose body can be removed while the module still imports, with a
  **non-flaky killing set**: existing tests that fail when the body is replaced by
  `raise NotImplementedError` (so its behavior is actually tested).
- Exclusions: trivial bodies (≤ 2 statements, pure delegation, properties returning a field), generated code,
  functions whose only tests are snapshot or golden files of the function itself, and dunder methods (configurable).
- Exclusivity key: the function qualname. Units in one variant may be in the same module, which makes the task
  harder (less surrounding context). Optional knob `max_per_module`.
- Features: body size (statements, cyclomatic complexity), number of call sites, number of internal APIs used,
  docstring present, killing tests visible or hidden, module depth, publicness.

## 2. Variant space and knobs

| Knob | Values | Direction | Effect |
|---|---|---|---|
| `n` (units) | 1–20 | harder up | Number of functions removed |
| `keep_docstring` | true / false | harder when false | Keep the removed function's docstring and signature comments |
| `keep_tests_visible` | `all` / `partial` / `none` | harder with none (`harder_up` along this order) | Whether the killing tests ship with the task (hidden tests always exist in the verifier) |
| `stub_style` | `raise` / `pass` / `delete` | harder with delete | `raise NotImplementedError`, an empty `pass` body, or the whole function removed (signature must be inferred from call sites) |
| `hint_level` | 0–2 | harder at lower values | 1 = list the functions to implement (default for `raise`/`pass`, which reveal them anyway); 2 = also list the tests that exercise them |

## 3. Materialized task

- **Agent environment:** the repository with unit bodies stubbed per `stub_style`; visible tests per
  `keep_tests_visible`; instruction lists the functions (per hints) and says "restore the behavior expected by the
  rest of the codebase; do not change other code or tests".
- **Verifier** (separate, no network): copy the agent's package (artifact); run the hidden suite
  (`-o pythonpath=.`). A unit is **solved** iff all its killing tests pass. Regressions are failing tests that are
  not explained by unsolved units. Rewards per the common contract (`binary` = all units solved and no regressions,
  `fraction` = share solved).
- **Oracle:** the original bodies (`reward 1`). **Nop:** stubs left in place (`reward 0`, all units unsolved).

**Task layout [DEFAULT, Phase 1].** Tasks do not copy the repository. `environment/Dockerfile` starts
`FROM` the repository base image (the clean fork at `/app`, visible tests only, no `.git`, no bytecode)
and applies a thin overlay: `environment/overlay.json` (`{schema_version, base_image,
repo_asset_version, repo_root: "/app", files: [{path, sha256, mode}], delete: [paths]}`, sorted) plus
`environment/overlay/<path>` holding **whole replacement files** (never diffs, which would reveal the
original bodies). For `reconstruct` the overlay holds the stubbed modules and the test files with
withheld tests removed. The verifier image starts from the same base image **and applies the same
overlay**: Harbor skips an artifact that no longer exists, so an agent that deletes the package is graded
against the stubs, not the pristine originals. The verifier bundle (`tests/`) adds pristine copies of every
test file (hidden ones included, `tests/suite/`) and the original unit modules (`tests/originals/`, for
the AST check); the oracle (`solution/files/`) holds the original modules.

## 4. Composition and gates

Composition rule `all` (binary) or `fraction`. Gates in addition to the common ones: per-unit observability within
the variant (restoring one body flips its killing tests), oracle 1, nop 0, determinism, and a leak scan (no copy of
the original body anywhere in the agent tree, including `.pyc`, docs examples that quote it verbatim, or git
objects).

## 5. Memorization note

For popular public repos a model may reproduce bodies from pretraining memory. Fork renaming
([D-24](00-vision-and-decisions.md#d-24)) reduces this but does not remove it, so reports show a memorization
probe: pass rate on public versus private or less popular repos at equal predicted difficulty. For private repos
this concern mostly disappears, which is exactly the specialization setting.

## 6. Phase 1 implementation choices [DEFAULT]

Recorded while implementing v0.1; each may be refined.

- **Units.** A candidate needs at least `constraints.min_body_statements` (default 3) statements in
  the function index, and is excluded if it is test code, nested, a dunder (unless `include_dunders`),
  a property/abstract/overload, pure delegation (single call or `return <call|name|attribute>`), or
  in a file whose first lines say `@generated`, `DO NOT EDIT` or `auto-generated`. The killing set is
  found in one sandbox batch: the covering tests (coverage map) are run once on the clean fork and
  once per candidate with the body replaced by `raise NotImplementedError`. Tests that already fail
  on the clean fork are ignored. Unit ID payload: file, qualname and the whitespace-normalized
  function source. Exclusivity key: `<file>::<qualname>`.
- **`n` is the spec's unit count**, not a knob value; knobs are `keep_docstring` (default true),
  `keep_tests_visible` (default `partial`), `stub_style` (default `raise`) and `hint_level` (default 1).
- **Visible tests.** The onboarding hidden split never ships to agents (otherwise reconstruct
  tasks would leak bugfix's hidden tests). `all` ships every visible killing test, `none` none,
  `partial` withholds a seeded half of the visible killing tests (`rng("materialize", variant_id,
  "partial_tests")`). Withholding is per test function (all parametrizations).
- **Instruction.** Always states how many functions were removed. Hint level 1 lists them; level 2
  also lists the *shipped* killing tests (hidden test names are never revealed).
- **Graded tests.** Per unit, the verifier grades the killing tests that no other unit of the variant
  shares (all of them if none is exclusive), so one unsolved unit does not mark its neighbours unsolved.
  A unit also counts as solved if its function is AST-identical (docstring ignored) to the original.
  Regressions are failing suite tests not in the full killing set of an unsolved unit.
- **Verifier hardening.** The pristine repository `conftest.py` files are kept (repos rely on their
  fixtures), so there is no `--noconftest`. Instead `conftest.py`, `sitecustomize.py`,
  `usercustomize.py`, `.pth` and compiled files are scrubbed from the artifacts. pytest runs as
  `python -B -s -m pytest -p no:cacheprovider -o pythonpath=". <source roots>"` with a clean
  environment (`PYTHONHASHSEED=0`, no inherited `PYTHON*` variables). `-I` is not used for the pytest
  subprocess because it ignores `PYTHONDONTWRITEBYTECODE` and `PYTHONHASHSEED`; stale bytecode then
  hides same-size code changes. `--timeout` is passed when `pytest-timeout` is installed in the image.
  Verifier crashes report `infra_error_kind: "verifier_crash"`.
- **Gates** run the verifier through the sandbox: oracle (reward 1, all solved, no regressions), nop
  (reward 0, all unsolved), determinism (nop and oracle twice each, `units.json` equal without
  `timings`), observability (oracle with every other unit re-stubbed must solve the unit), and leak
  scan (no unit ID or whitespace-normalized original body in the emulated agent `/app`, `environment/`
  or the instruction; no `.git`, `__pycache__` or `.pyc`).

## 7. Later [LATER]

Class- or module-level reconstruction; reconstruction from docs only (no tests visible, no call sites); API
migration tasks (rewrite call sites to a new internal API).
