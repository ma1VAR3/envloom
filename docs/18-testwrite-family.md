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
  removed per `existing_tests`). Instruction: write tests for `<scope>` into `tests/envloom_generated/` (path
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

## 4. Composition

Rule `fraction` ([04 §4](04-family-interface.md)): expected reward is the mean of per-mutant kill probabilities
(with the rollout random effect from [06](06-difficulty-model.md)). The difficulty model treats each mutant as a
unit, so experience transfers across variants that share mutants.

## 5. Gates (in addition to the common gates)

Oracle passes threshold; nop scores 0; clean run of the oracle tests is deterministic (2 runs); every unit is killed
by the oracle tests individually; the semantics-preserving rewrite of the scope passes the oracle tests; total
verifier time ≤ budget (mutant runs × test time).

## 6. Later [LATER]

Property-based test targets; flaky-test penalties; test readability scoring (would need an LLM judge, Tier 3);
cross-module integration tests; test *repair* tasks (fix broken tests after an intended behavior change).
