# S1: Harbor version, task format and backends

- **Date:** 2026-11-30
- **Question (Q-03):** Which Harbor version do we pin? What changed in the task format since 0.15.0 (the version
  the prior project used)? Do separate verifier environments, `artifacts`, network allowlists, the agents we need
  and cloud backends work the way our spec assumes?
- **Method:** PyPI metadata; Harbor docs pages and CHANGELOG/releases (read via a fetch agent). Not yet tested
  by running Harbor locally. That is the first Phase 1 task (see Recommendation).

## Findings

**Version.** Latest release is **v0.27.0** (2026-11-21, PyPI `harbor`). The prior project pinned 0.15.0.
[releases](https://github.com/harbor-framework/harbor/releases)

**task.toml** ([configuration docs](https://docs.harborframework.com/tasks/configuration)):
- `schema_version` default shown in the docs is `"1.4"`. The CHANGELOG says new tasks defaulted to `"1.3"` from
  2026-05-30 and an *unreleased* entry moves the format to `"1.4"` (verify which v0.27.0 writes and accepts).
- Sections: `[task]` (`name`, `authors`, `description`, `keywords`), free-form `[metadata]`, `[environment]`
  (`build_timeout_sec`, `network_mode`, `allowed_hosts`, `docker_image`, `os`, `cpus`, `memory_mb`, `storage_mb`,
  `gpus`, `env`, `healthcheck`, `workdir`, `skills_dir`, `mcp_servers`, …), `[agent]` (`timeout_sec`,
  `network_mode`, `allowed_hosts`, `user`), `[verifier]` (`timeout_sec`, `network_mode`, `allowed_hosts`, `env`,
  `user`, `environment_mode`, `[verifier.environment]`), `[solution]` (`env`); top-level `artifacts`, `source`,
  `multi_step_reward_strategy`, `[[steps]]`.
- **`artifacts`** is still top-level: a list of strings or `{source, destination, exclude}` tables, snapshotted
  after the agent runs and before verification. The CHANGELOG says artifacts uploaded to a separate verifier are
  sanitized the same way on every provider, and artifact `destination` must be relative (no `..`).
- Since 2026-05-21, `cpus`/`memory_mb`/`storage_mb`/`gpus` have **no defaults**. We must always set them.
- Rewards: verifiers write `/logs/verifier/reward.txt` **or `/logs/verifier/reward.json`** (named numeric values).
  [overview](https://docs.harborframework.com/tasks/overview)

**Separate verifier.** `verifier.environment_mode = "shared" | "separate"`. Declaring `[verifier.environment]`
(same schema as `[environment]`) implies `separate`. `harbor task init` now scaffolds `separate` by default
(breaking change in the CHANGELOG). Verifier-specific images take precedence over the agent image.

**Network** ([network policies](https://docs.harborframework.com/tasks/network-policies)): modes `no-network`,
`public`, `allowlist` (`allowed_hosts`: exact host, `*.wildcard`, IPv4, CIDR). Per-phase overrides: `[agent]`
applies to `agent.run()`, `[verifier]` to `verify()`, `[verifier.environment]` is the separate verifier's
baseline. Allowlist is supported on **docker**, podman, daytona, e2b, modal, runloop, tensorlake and others, with
caveats per provider. Tasks requesting an unsupported mode are rejected at validation. This resolves the 0.15.0
problem where docker rejected allowlists. `no-network`/`allowlist` disable built-in web tools by default.
Open issue [#3688](https://github.com/harbor-framework/harbor/issues/3688): run-time `--allow-environment-host`
does not reach an explicit `[verifier]` policy. It doesn't affect us, since our verifiers are `no-network`.

**Agents** ([pre-integrated agents](https://docs.harborframework.com/agents/pre-integrated-agents)): `oracle`,
`nop`, `mini-swe-agent`, `claude-code`, `openhands`, `swe-agent`, `terminus-2` and ~40 others. Select with
`-a <agent> -m <provider/model>`. Model slugs use LiteLLM provider resolution (e.g. `openrouter/…`,
`hosted_vllm/…`). Agent env vars via `--ae`.

**Backends:** local Docker by default. `--env <provider>` selects cloud sandboxes (Daytona, Modal, E2B, Runloop,
Tensorlake, LangSmith, Blaxel, Novita, Snowflake (v0.26), and others).

**RL docs:** the RL page could not be fetched (redirect to GitHub returned 503). Trainer-side findings are in
[S2](S2-trainer-integrations.md).

## Recommendation

1. **Pin `harbor==0.27.0`** (`harbor.version` in config; a `envloom doctor` check warns on mismatch).
   Re-evaluate on each Harbor minor release via Dependabot.
2. **Generated task.toml** (bugfix): set `schema_version` to whatever `harbor` 0.27.0 scaffolds (verify with
   `harbor task init` in Phase 1); `[verifier] environment_mode = "separate"` with `[verifier.environment]`
   `network_mode = "no-network"`; `[agent] network_mode = "no-network"` (offline repos, D-03); **explicit**
   `cpus`/`memory_mb`/`storage_mb` everywhere; top-level `artifacts = ["/app/<pkg>"]`.
3. **Write both reward files**: `reward.txt` (scalar, default mode) **and** `reward.json` with named values
   `{"reward": r, "fraction": f, "regressions": n, "infra_error": 0|1, "unit/<unit_id>": 0|1}`. Trainers that read
   `reward.json` (e.g. verifiers' `reward_key`) then surface per-unit outcomes as metrics with **no custom code**.
   `units.json` remains the full contract (docs/04 §3).
4. **Pre-built images**: support both `environment/Dockerfile` and an optional pushed `docker_image` reference.
   Some trainers reject Dockerfile-only single-container tasks ([S2](S2-trainer-integrations.md)). Closes most of
   Q-11; registry choice stays with the user.
5. **First Phase 1 task:** a `docker`-marked smoke test that runs `harbor run -a oracle` and `-a nop` on a tiny
   generated task with 0.27.0 and checks the reward files, the separate verifier and no-network.
