# 10 — LLM usage tiers and toggles

Decision: [D-11](00-vision-and-decisions.md#d-11). Principle: **use deterministic grounding wherever possible;
where an LLM is used, verify its output deterministically; keep LLMs out of rewards unless nothing else works.**

## 1. Tiers

| Tier | Where the LLM is used | Must be checked by | Default |
|---|---|---|---|
| **0** | Nowhere | — | Always available; every family MUST work at Tier 0 (with reduced capability, e.g. no hidden-only units) |
| **1** | Build time only, never in rewards: grounding audit, naturalization, instruction wording variants, environment-setup helper, probe-score feature | Deterministic gates (verbatim quote match + two-judge agreement; equivalence check; tests green; leak scan) | On |
| **2** | LLM-authored units (e.g. realistic regressions) | Same unit gates as Tier-0 units | Off (per-family toggle) |
| **3** | LLM judge inside the reward (e.g. quality of a free-text audit report) | Agreement checks, calibration on labeled samples; marked in every report | Off |

## 2. Roles and toggles

Toggles are per family and per role, in config ([12](12-config-reference.md)):

```yaml
llm:
  providers:                       # default: OpenRouter, so one key covers Claude and open models
    openrouter: {base_url: "https://openrouter.ai/api/v1", api_key_env: OPENROUTER_API_KEY}
    anthropic: {api_key_env: ANTHROPIC_API_KEY}
  defaults: {provider: openrouter, model: anthropic/claude-haiku-5.5, max_tokens: 4096}
  cache: {mode: record}            # record | replay | refresh
  budget_usd: 10                   # hard cap for build-time LLM use per command
families:
  bugfix:
    llm:
      grounding_judges: {enabled: true, models: [anthropic/claude-haiku-5.5, qwen/qwen3.8-27b], require_agreement: true}  # Tier 1; different model families
      naturalize:       {enabled: true, model: anthropic/claude-sonnet-5.5}   # Tier 1
      instruction_variants: {enabled: false}                        # Tier 1
      probe_feature:    {enabled: false}                            # Tier 1
      author_units:     {enabled: false, model: anthropic/claude-sonnet-5.5, share: 0.3}   # Tier 2
      reward_judge:     {enabled: false}                            # Tier 3 (not applicable to bugfix)
onboarding:
  llm_env_helper: {enabled: true}                                   # Tier 1
```

Model IDs above are OpenRouter slugs (`anthropic/claude-haiku-5.5`, `qwen/qwen3.8-27b`, …). With the direct
`anthropic` provider use Anthropic IDs (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`). Any provider can
be configured. Keys are read only from the environment variable named in `api_key_env`. For local development keep
them in a git-ignored `.env` (template: `.env.example`) and run `uv run --env-file .env …`. Defaults SHOULD favor the cheapest model that passes the
deterministic checks; the second grounding judge SHOULD be a different model family than the first to reduce
correlated errors (verify availability).

## 3. Enforcement

- `envloom.llm` refuses calls whose `(tier, role)` is disabled for the calling family and records every call in the
  cache with its tier and role.
- Reports state which tiers/roles were used, call counts and cost; data cards list them.
- Reward code paths are statically checked in tests to make no LLM calls unless Tier 3 is enabled for that family.
- [DEFAULT] **Rollouts are not tiered.** Calls of the model *under evaluation* during offline rollouts
  (calibration, batch generation, `envloom tasks run`) go through `envloom.llm.rollout` with role `rollout` and
  tier 0: they are not envloom's own LLM use, are not cached (a replayed transcript would not measure the
  model; the trajectory is the record) and are budgeted per run, not by `llm.budget_usd`. Each rollout emits
  one `llm_cost` event with role `rollout` ([08 §5](08-api-and-integrations.md#runner)).

## 4. "More LLM" configuration (offered as a preset)

`presets/llm-heavy.yaml`: Tier 2 authored units at a higher share, instruction variants on, probe feature on,
second-opinion grounding with a stronger model. Still no Tier 3 for bugfix (its reward is fully grounded).

## 5. Later [LATER]

Tier 2 for `docsaudit`/`prreview` (LLM-written plausible doc errors and benign diff hunks); Tier 3 only for families
whose outputs cannot be structured; judge calibration tooling.
