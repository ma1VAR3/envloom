# S3: Calibration models, hosting and prices

- **Date:** 2026-11-30
- **Question (Q-04):** Are the planned calibration profiles (D-14) hosted and affordable within $50/month (D-15)?
  What are their context limits?
- **Method:** Provider pages and price aggregators (snapshots from 2026-11). Anthropic prices are from the Claude
  API reference cached 2026-11-03. **No rollouts run yet.** The 10-rollout smoke test needs an API key and owner
  approval (it costs money).

## Findings

| Profile | Host | Input / output per M tokens | Context served | Notes |
|---|---|---|---|---|
| **Qwen3-14B** (student proxy) | OpenRouter `qwen/qwen3-14b` | **$0.12 / $0.24** (BenchLM, 2026-11-23; older pages show $0.10 / $0.22) | **~41K** | Native context is 32K (extendable). Provider caching not confirmed |
| **Qwen3.8-27B** (fallback student) | Groq `qwen/qwen3.8-27b` | **$0.80 / $4.00**; Batch −50%; repeated-prefix cache −50% | **131K** (native 262K) | Listed as **preview** on Groq |
| **Claude Haiku 5.5** (second profile) | Anthropic API `claude-haiku-5-5` | **$0.10 / $0.50** for prompts ≤ 100K; $0.50 / $2.50 above | 1M | Prompt caching available |
| Claude Sonnet 5.5 (showcase) | Anthropic API `claude-sonnet-5-5` | $2.00 / $10.00 | 1M | Use sparingly |

Sources: [OpenRouter Qwen3-14B](https://openrouter.ai/qwen/qwen3-14b),
[BenchLM OpenRouter prices](https://benchlm.ai/hosts/openrouter),
[Groq Qwen3.8-27B](https://console.groq.com/docs/model/qwen/qwen3.8-27b.md),
[Groq pricing guide](https://www.morphllm.com/groq-pricing), Anthropic Claude API model table (2026-11-03).

**Rough cost per rollout.** An agent loop resends its growing context every step. Assume 50 steps with an
average 30K-token prompt, i.e. ~1.5M input tokens and ~25K output tokens per rollout:

| Profile | No caching | Notes |
|---|---|---|
| Qwen3-14B (OpenRouter) | ≈ $0.19 | The 41K context caps rollouts at roughly 30–50 steps on small repos |
| Haiku 5.5 | ≈ $0.16 | Less with prompt caching; prompts above 100K cost 5× |
| Qwen3.8-27B (Groq) | ≈ $1.30 (≈ $0.70 with prefix cache) | Too expensive for routine calibration on our budget |

At ~$0.15–0.20 per rollout, **$50/month buys ~250–330 cheap rollouts**. That covers E2 (designed variants, 2
profiles, 4 rollouts each, 2–3 repos) if we limit it to ~150 rollouts per profile.

## Update (2026-11-30): live OpenRouter model list

`GET https://openrouter.ai/api/v1/models` (no key needed) on 2026-11-30 shows:

| Model id | Input / output per M | Context listed |
|---|---|---|
| `qwen/qwen3.8-27b` | **$0.06 / $1.96** | 1,024,000 (native is 262K; check the served limit) |
| `qwen/qwen3-14b` | $0.12 / $0.24 | 40,960 |
| `anthropic/claude-haiku-5.5` | $0.10 / $0.50 (`:batch` $0.05 / $0.25) | 1,000,000 |

Qwen3-8B is not listed. With the same 1.5M-input / 25K-output rollout as above, Qwen3.8-27B via OpenRouter costs
**≈ $0.14 per rollout**: the cheapest option, without the 41K context limit. That supersedes recommendation 1
below. Haiku 5.5 is also served by OpenRouter, so one OpenRouter key covers every development profile.

## Recommendations

1. ~~Keep Qwen3-14B as the student proxy~~ → **superseded by the update above: Qwen3.8-27B via OpenRouter is the
   main calibration proxy; Qwen3-14B is the small-student check.** Original text: Constraint: 41K context.
   Calibration variants stay small (n ≤ ~6 units, hints allowed) with step caps around 40. Record the context
   limit in the profile (`limits.max_context_tokens: 40000`).
2. **Haiku 5.5 is the main second profile.** It is as cheap as the student proxy per input token, supports
   caching, and has a large context.
3. ~~Qwen3.8-27B only for small, targeted runs~~ (the ~5× cost applied to Groq only; superseded).
4. **Stand-in checkpoint ladder (E3):** Qwen3-14B → Qwen3.8-27B → Haiku 5.5 (→ Sonnet 5.5 for a handful). Verify
   Qwen3-8B hosting and price before E3.
5. **Next step (needs approval + API keys):** a 10-rollout smoke test, ≈ $2: 5 × Qwen3-14B and 5 × Haiku 5.5 on
   one tiny task. Check tool-calling reliability in mini-swe-agent, real token counts, and whether the 41K
   context is enough. Update this note with measured numbers.
