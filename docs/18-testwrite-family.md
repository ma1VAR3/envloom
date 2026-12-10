# 18 — The `testwrite` family (v0.1)

**Task:** write tests for a module of the repository that would catch regressions. The reward is the fraction of a
**held-out pool of mutants** (small behavioral changes the agent never sees) that the agent's tests detect, and it
counts only if the tests pass on the unmodified code. No prose documentation is needed, so this family works on
any repo with a test suite, including private code. Decision: [D-35](00-vision-and-decisions.md#d-35).

Why mutation score: line coverage rewards executing code, not checking it. Mutation score rewards tests whose
assertions depend on behavior. It is the practical proxy for "checked coverage". Prior work: TestGenEval,
SWE-Mutation, TestSuiteBench, MIST-RL, TestSmith ([16](16-prior-work-and-archive.md)). These are benchmarks or
toy-scale RL; repo-scale, calibrated, generated training tasks are the gap.

## 1. Units: held-out mutants

- Source: the same mutation operators and pipeline as `bugfix` ([05 §1](05-bugfix-family.md#1-units-planted-bugs)),
  scoped to the target module. A `testwrite` unit is a **mutant killed by at least one existing test** (so it is a
  real behavioral change, which also sidesteps the equivalent-mutant problem). Naturalization is not needed, because
  the agent never sees mutants.
- The *existing tests that kill it* are recorded but **not shipped**. See §3 for what the agent sees.
- Exclusivity key: none (mutants are applied one at a time by the verifier, never combined).
- Features: operator, function size and complexity, publicness, how many existing tests kill it (a proxy for how
  "easy" the mutant is), whether it changes return values vs exceptions vs side effects.

## 2. Variant space

- **Units:** a set of `n` mutants inside the **target scope** (default: one module; knob `scope` ∈ {function,
  class, module}).
- **Knobs:**

| Knob | Values | Direction | Effect |
|---|---|---|---|
| `scope` | function / class / module | harder as scope grows | How much code the tests must cover |
| `visibility` | `white_box` / `black_box` | harder for black_box | Black box: the agent sees only the public API signatures and docstrings of the scope, not the implementation |
| `existing_tests` | `none` / `partial` / `full_minus_scope` | harder with none | How much of the repo's own test suite is shipped. Tests that kill the unit mutants are always withheld |
| `hint_level` | 0–2 | harder at lower values | 1 = list the functions under test; 2 = also name the behaviors (exceptions, edge cases) mutants touch |
| `n` (unit count) | 5–200 | composition | More mutants make the score less noisy, not harder per se; the teacher mainly uses scope/visibility |

## 3. Materialized task

- **Agent environment:** the repository at the clean state, with the target scope's killing tests removed (and more
  removed per `existing_tests`). Instruction: write tests for `<scope>` into `tests/generated/` (path
  configurable); tests must pass on the current code; do not modify library code.
- **Verifier** (separate, no network):
  1. Copy only the agent's test directory (artifact). Library code comes from the pristine fork, so agent edits to
     library code have no effect.
  2. **Clean run:** the agent's tests must pass on the clean code (`-o pythonpath=.`, per-test timeout). If any
     fails, the reward is 0 (`gate_failed: clean_run`).
  3. **Mutant runs:** for each unit, apply the mutant, run the agent's tests, and record `killed` if any test fails
     or errors for a behavioral reason. Timeouts count as killed only if the clean run was fast; otherwise the result
     is `error`. Runs are parallelized and limited to tests that cover the mutated lines (coverage map).
  4. **Anti-gaming:** a test suite that fails whenever *any* code changes (e.g. hashing source files, asserting on
     `inspect.getsource`) is detected by running the agent's tests on a **semantics-preserving rewrite** of the
     scope (the naturalizer's equivalence-checked rewrite). They must still pass, otherwise the reward is 0
     (`gate_failed: brittle`). Static checks also flag reading library source files from tests.
  5. Per-unit outcome: `solved` = mutant killed. Reward (`fraction`) = killed / n. `binary` mode = killed / n ≥
     threshold (knob `pass_threshold`, default 0.8).
- `units.json` / `reward.json` follow the common contract ([04 §3](04-family-interface.md)).
- **Oracle solution:** the withheld original killing tests. They must score ≥ the threshold, otherwise the variant is
  rejected (it would mean the units aren't killable with the given scope). **Nop:** no tests, so reward 0.
  **[DEFAULT]** The oracle copies only killing tests that survive relocation into `output_dir` (modules without
  `__file__` or relative imports; `evidence.oracle_tests`); a unit with none is rejected at build time
  (`oracle_not_relocatable`). All killing tests are still withheld from the agent.

**Task layout [DEFAULT, Phase 1].** As for `reconstruct` ([19 §3](19-reconstruct-family.md#3-materialized-task)),
tasks ship a thin overlay on the repository base image instead of a copy of the repository:
`environment/overlay.json` plus whole replacement files. Withheld tests are removed per test function;
test files whose every test is withheld are listed in `delete`. The black-box view is part of the
overlay: the scope's module is deleted and a `<module>.pyi` with signatures and docstrings is added, and a
build stage compiles the module with the image's own Python (`compileall -b`) so the sourceless `.pyc` is
importable and the agent can run its tests. The verifier image starts from the same base image with its
own overlay (only the withheld tests removed, white box), so agent tests cannot import withheld tests;
mutants are applied to the pristine library there. The bundle adds the rewritten scope
(`tests/rewrite/`), and the oracle is the withheld killing tests (`solution/files/<output_dir>/`).

## 4. Composition

Rule `fraction` ([04 §4](04-family-interface.md)): expected reward is the mean of per-mutant kill probabilities
(with the rollout random effect from [06](06-difficulty-model.md)). The difficulty model treats each mutant as a
unit, so experience transfers across variants that share mutants.

## 5. Gates (in addition to the common gates)

Oracle passes threshold; nop scores 0; clean run of the oracle tests is deterministic (2 runs); every unit is killed
by the oracle tests individually; the semantics-preserving rewrite of the scope passes the oracle tests; total
verifier time ≤ budget (mutant runs × test time).

## 6. Phase 1 implementation choices [DEFAULT]

- **Units.** Mutants come from any `envloom.mutation.base.MutantGenerator`; the family resolves the shared
  libcst operators (`envloom.mutation.operators`) lazily. At most `max_mutants_per_function` (default 5)
  are kept per function, picked with `rng("assets", repo_id, "testwrite", "select", file, qualname)`.
  A mutant is validated in a sandbox batch against the tests covering its lines (falling back to the
  function's lines): killed by at least one test that passes on the clean fork, not a timeout, no
  collection error. Unit ID payload: file, qualname, operator, line span, original and replacement text.
- **`n` is the spec's unit count.** All units of a variant must share one scope instance: one module
  (`module`), one class's methods (`class`) or one function (`function`); checked at materialization.
  Neighbors only widen the scope to `module`, which is always compatible.
- **`existing_tests`.** The onboarding hidden split never ships. `full_minus_scope` withholds only the
  variant's killing tests; `partial` also withholds every test covering the scope; `none` withholds all
  tests. **Defaults:** `scope=module`, `visibility=white_box`, `existing_tests=full_minus_scope`,
  `hint_level=1`, `pass_threshold=families.testwrite.pass_threshold` (0.8); reward mode `fraction`.
  Hint level 2 names behaviors per function from the operators (e.g. "boundary conditions").
- **Semantics-preserving rewrite.** A minimal, deterministic libcst rewrite inside the family
  (`envloom.families.testwrite.rewrite`): locals of functions without `locals()`/`eval`-style
  introspection are renamed `<name>_<k>`, comments are removed, and at level `full` docstrings are removed.
  At build time each module's rewrite is validated against its covering tests (`full`, then
  `keep_docstrings`); units in modules with no valid rewrite are rejected. It is a stand-in for the
  shared rewrite utility of the bugfix pipeline.
- **Verifier.** The agent's directory is scrubbed of `conftest.py`, `.pth` and compiled files. Clean run
  failures (failures, errors, timeouts or a pytest exit code other than 0/5) give reward 0 with
  `signals.gate_failed: "clean_run"`. An empty directory scores 0 (`no_tests`). A rewrite failure gives
  reward 0 with `gate_failed: "brittle"`. Mutant runs use `-x`, one tree copy per worker
  (`verifier.max_workers`, default 4), and run **all** agent tests rather than only covering ones,
  because the coverage map covers the repository's tests, not the agent's. Timeout per mutant run
  is `max(min_mutant_timeout_s, 10 x clean run)`; a timeout kills the mutant if the clean run took at
  most `fast_clean_run_s` (default 20 s), otherwise the unit is `error`. Pytest exit codes 1 and 2
  count as kills, 0/5 as survival, others as `error`. Static flags (`inspect.getsource`, `.py` file
  access, `__file__`, code objects, `hashlib`, `linecache`, package data) are reported in
  `signals.static_flags` and `signals.reads_library_source` without affecting the reward. Pytest runs
  as for `reconstruct` ([19 §6](19-reconstruct-family.md)): `-B -s`, clean environment, no `-I`.
  Crashes report `infra_error_kind: "verifier_crash"`.
- **Binary composition** is a Poisson-binomial tail at `ceil(pass_threshold x n)` (`threshold_fraction`).
- **Gates:** oracle (no gate fired, every unit killed, so fraction 1 >= threshold), nop (reward 0, all
  unsolved), determinism (as reconstruct), rewrite (oracle tests not `brittle`), budget (oracle verifier
  run <= half of `verifier.total_timeout_s`), and leak scan (no unit ID, withheld test definition,
  `.git`/bytecode, or black-box source in the emulated agent `/app` or `environment/`).

## 7. Later [LATER]

Property-based test targets; flaky-test penalties; test readability scoring (would need an LLM judge, Tier 3);
cross-module integration tests; test *repair* tasks (fix broken tests after an intended behavior change).
