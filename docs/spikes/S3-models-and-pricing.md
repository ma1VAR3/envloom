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

## Smoke test results (2026-11-30)

Tiny two-bug task (one visible, one hidden-only regression in a 2-function package), Harbor 0.27.0, local Docker,
`mini-swe-agent` via OpenRouter, separate no-network verifier writing `reward.txt`, `reward.json` and `units.json`.
Controls: `oracle` → reward 1 (both units solved), `nop` → reward 0 (both unsolved). 5 rollouts per model,
plus one probe rollout. Costs are the values Harbor reports (OpenRouter pricing).

| Model | Pass | Steps | Input tok (cached) | Output tok | Mean cost / rollout |
|---|---|---|---|---|---|
| `qwen/qwen3.8-27b` | 5/5 | 9–14 | 25–60K (≈85% cached) | 3.1–5.6K | $0.0094 |
| `anthropic/claude-haiku-5.5` | 5/5 | 5–7 | 8–22K (≈70% cached) | 1.0–2.0K | $0.0011 |
| `qwen/qwen3-14b` | 5/5 | 9–12 | 19–32K (no caching) | 1.8–3.7K | $0.0036 |

Total spend: **≈ $0.08**.

**What we learned**
- Plumbing works end to end: key loading via `harbor run --env-file .env`, LiteLLM model slugs `openrouter/<id>`,
  tool calling in mini-swe-agent for all three models, separate verifier, artifacts re-materialized at their
  source path in the verifier, and per-unit `reward.json` values.
- **Output tokens matter for Qwen3.8-27B.** It writes ~3–5K output tokens per short episode at $1.96/M, and
  OpenRouter's prompt caching cuts its input cost. Haiku 5.5 was ~8× cheaper per rollout here, mostly because it
  needed fewer steps. Re-measure on realistic tasks before fixing the cost model.
- **The task was far too easy** (15/15). Real calibration variants must be much harder; the 41K context of
  Qwen3-14B was not exercised.
- **Verifier bug found:** `python -I` removes the working directory from `sys.path`, so hidden tests could not
  import the package (a collection error, which scored every run 0). The fix is pytest `-o pythonpath=.`. docs/05
  §4 now requires it, and the gates catch it (oracle must score 1).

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
5. ~~Smoke test~~ **done** (see results above). Next measurement: the same three models on a realistic bugfix
   variant in Phase 1, which tests the 41K context and gives realistic step and token counts for the cost model.
