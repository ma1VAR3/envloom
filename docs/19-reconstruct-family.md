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
| `keep_tests_visible` | `all` / `none` / `partial` | harder with none | Whether the killing tests ship with the task (hidden tests always exist in the verifier) |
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

## 6. Later [LATER]

Class- or module-level reconstruction; reconstruction from docs only (no tests visible, no call sites); API
migration tasks (rewrite call sites to a new internal API).
