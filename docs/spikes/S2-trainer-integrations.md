# S2: Trainer integration hook points

- **Date:** 2026-11-30
- **Question (Q-02, Q-10, Q-11):** Where can a *dynamic* task source and a result callback plug into SkyRL,
  Prime Intellect verifiers/prime-rl, TRL and OpenEnv? How do they read rewards, mask failed rollouts, and handle
  eval-only rollouts and policy versions?
- **Method:** Read the published wheels' source (SkyRL 0.5.0, verifiers 0.4.1, TRL 1.19.0; downloaded from PyPI
  into a scratch dir, not executed) plus the TRL Harbor docs and the OpenEnv README. The SkyRL Notion post and the
  verifiers docs site could not be fetched.

## Findings

### SkyRL 0.5.0 (`skyrl.integration.harbor`)
- **Tasks:** `HarborTaskDataset(data_files: list[str])` scans directories for task dirs once at construction and
  yields `{"prompt": <task path>, "env_class": None, "env_extras": {...}, "uid": <index>}`. It is static, but
  it's a plain class with `__getitem__`/`__len__`/`__iter__`/`collate_fn`, so the prompt is just a task-directory
  path.
- **Rollouts:** `HarborGenerator(GeneratorInterface)` runs Harbor trials against the trainer's vLLM endpoint
  (`hosted_vllm/<model>`), and requires `step_wise_trajectories=true`. The reward is
  `verifier_result.rewards["reward"]`.
- **Masking:** if any rollout of a prompt fails (agent timeout or error), *all* rollouts of that prompt are masked
  (loss mask 0). This is conservative group masking, so our infra-error flag maps onto it naturally.
- **Async:** SkyRL documents fully-async training with in-flight weight updates (not read in detail).
- **Hook point:** subclass `HarborGenerator` and wrap generation. Before: take task paths from our `TaskSource`.
  After: call `session.report()` with the trial's `units.json` and the current policy version. Feed the trainer
  a dataset proxy whose items are our task paths. Whether SkyRL's dataloader tolerates a dataset that changes
  length is unknown. If it doesn't, use a fixed-length "slot" dataset where each item is resolved lazily by the
  generator.

### Prime Intellect verifiers 0.4.1 (`verifiers.v1.tasksets.harbor`)
- **Tasks:** `HarborTaskset` loads from a Harbor Hub package/registry (`dataset`, `registry_path`, `tasks`
  subset). The base `Taskset` has **`INFINITE: bool`** and **`load() -> Iterable[Task]`**, so a taskset can yield
  tasks forever, plus views (`shuffle`, `take`, `select`). **This is the cleanest dynamic hook of the four:** an
  `EnvloomTaskset` with `INFINITE = True` whose `load()` pulls from our `TaskSource`.
- **Rewards:** reads `/logs/verifier/reward.json` (named finite numbers) or the legacy `reward.txt`.
  `task.reward_key` (default `"reward"`) selects the training reward, and **other named values are kept as
  metrics**. Per-unit outcomes written into `reward.json` therefore show up as metrics for free (see S1
  recommendation 3).
- **Constraints:** "Single-container Dockerfile-only environments are rejected unless `ignore_dockerfile`". Tasks
  need a pullable `docker_image` (or Compose). It runs separate verifiers in a second box (or
  `ignore_separate_verifier`). Task timeouts are ignored by default (`ignore_timeouts=True`).
- **Result callback:** not established from the code read. Candidates are the rubric/`@reward` decorator path or
  the rollout results the trainer logs. Needs a follow-up read of the prime-rl side.

### TRL 1.19.0 (`trl.experimental.harbor`)
- **Tasks:** `HarborSpec(dataset, agent="bash", environment_type="docker", num_tasks=None, indices=None, ...)` →
  `spec.train_dataset` (an HF dataset of rows read from task dirs), `spec.environment_factory`,
  `spec.reward_funcs`, which plug into `GRPOTrainer`. Selection is fixed (`num_tasks`/`indices`).
  ["Multi-suite training is not supported yet"](https://huggingface.co/docs/trl/en/harbor.md).
- **Rewards:** the default reward function returns `env.reward` per rollout (`GRPOTrainer`) or
  `environment_reward` (`AsyncGRPOTrainer`). **Hook:** pass our own reward function that returns the same
  rewards *and* calls `session.report()` as a side effect.
- **Dynamic tasks:** not supported by `HarborSpec`. It needs a custom dataset (TRL generally accepts HF datasets.
  Whether an `IterableDataset` works with `GRPOTrainer` is unverified).
- **Async:** `AsyncGRPOTrainer` trains on Harbor `TrainingTrace` captures (example `examples/async_grpo_harbor`).

### OpenEnv (README)
- `reset()` / `step()` / `state()`, sync or async, over a WebSocket. Environments are served as Docker images,
  cloud sandboxes or HF Spaces. There is a Harbor integration that runs Claude Code, Codex, mini-swe-agent and
  others on Harbor tasks and captures `TrainingTrace`s. Used by TRL (`environment_factory`, `AsyncGRPOTrainer`)
  and SkyRL.
- **Hook:** an OpenEnv environment whose `reset()` pulls the next task from our `TaskSource` and whose terminal
  step reports the result. This is the most trainer-agnostic hook, at the cost of running a server.

### Cross-cutting
- **Eval-only rollouts:** none of the four exposes a documented "run without gradient" flag in what we read.
  This confirms Q-10's risk.
- **Zero-advantage filtering:** handled inside trainers (e.g. dynamic sampling) when present. We don't depend on it.
- **Policy version per rollout:** not exposed in the integration code we read. Adapters must stamp it themselves
  (e.g. the trainer's global step at generation time).

## Recommendations

1. **Adapter order for Phase 4:** (a) **verifiers**: `INFINITE` taskset backed by `TaskSource`, cleanest; (b)
   **SkyRL**: `HarborGenerator` subclass plus a task-path dataset proxy; (c) **TRL**: reward-function side
   channel plus a custom dataset; (d) **OpenEnv** server as the generic fallback; (e) plain Python/HTTP.
2. **Emit `reward.json` with per-unit named values** (S1 rec. 3) so all four trainers log unit outcomes without
   adapters. Adapters still send full `units.json` to `report()`.
3. **Infra errors:** map our `infra_error` onto each trainer's existing failure path (SkyRL masks the whole
   prompt group). The adapter should raise/flag rather than return reward 0.
4. **Held-out probes (Q-10):** default to *user-supplied* held-out evaluation. The session exposes
   `holdout_tasks()`, and the user runs them in their periodic eval loop and reports them with
   `is_eval_only=True`. In-loop no-gradient probes become an adapter feature only where the trainer supports it.
   Update docs/07 §5 accordingly.
5. **Policy version:** adapters stamp `policy_version` from the trainer's step or weight version at generation time.
6. **Images (Q-11):** support pushing pre-built images and writing `[environment].docker_image` (required by
   verifiers).
7. **Follow-ups (Phase 4):** read prime-rl's rollout/result path; test whether SkyRL and TRL accept datasets
   whose contents change during training.
