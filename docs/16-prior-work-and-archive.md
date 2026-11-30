# 16 — Prior work and archive map

## 1. Landscape (Nov 2026)

### Generators and datasets of SWE environments
| Work | What it does | What it does not do |
|---|---|---|
| **Repo2RLEnv** (Hugging Face; Apache-2.0; v0.9.5, Nov 2026; ~1.9k tasks on the Hub) | Repos → Harbor tasks via ~23 generators (PR/commit mining, CVE fixes, SWE-smith/R2E recipes, rebuild-a-feature); oracle/nop checks, wrong-solution probes, blind solver, LLM reviewer | No target-model calibration, no difficulty knobs/ladders, no online curriculum, no dedup across tasks; removed synthetic AST bugs (v0.8.3) as unrealistic; no hidden-only/spec-grounded bugs; test-writing only as a draft RFC |
| **SWE-smith** (~50k tasks, 128 repos) | Synthetic bugs (LLM rewrites, procedural, PR mirrors, combinations); one env per repo | One task per bug; existing tests must fail (no hidden bugs); no calibration |
| **R2E-Gym** (~8k) | Commit-derived synthetic tasks; hybrid verifiers | Issue-driven single bugs; no difficulty search |
| **SWE-rebench / V2** (21k Python; V2: 32k containerized, 20 languages; ICML 2026) | Continuous PR mining; agent-written installs; LLM-judge ensemble filtering | Historical issues only; no knobs/calibration |
| **SWE-Factory, SetUpAgent, RepoLaunch** | Automated environment setup | Environments only; setup still fragile (SetupBench: 39–57% success) |
| **SWE-Hub, BugPilot, Self-play SWE-RL, SWE-at-Scale** | Bug-injection pipelines (SWE-Hub cross-module regressions; BugPilot agent-made bugs; SSR test weakening) | Paper pipelines, not configurable tools; no online calibration |
| **SWE-sweep** (4,068 bugs, 100 repos, 22 languages), **Active-SWE** (400/1,663 tasks), **Bug Hunt Bench** (105 bugs) | Find-and-fix without issue reports | Fixed benchmarks; no doc grounding; no generator |
| **TestExplora** (2,389 tasks; docs as oracle), **TestGenEval**, **SWE-Mutation**, **TestSuiteBench**, **MIST-RL**, **TestSmith** | Test-generation benchmarks / RL rewards | Benchmarks or toy-scale RL; no repo-scale generator |

### Online selection and environment design (algorithms we borrow)
| Work | Idea we use |
|---|---|
| Online Difficulty Filtering (Bae et al., EACL 2026) | Learning signal peaks near p≈0.5; band filtering |
| DAPO dynamic sampling (arXiv 2503.14476) | Drop zero-variance groups (post hoc) — baseline |
| GRESO (NeurIPS 2025) | Zero-variance status is temporally consistent → skip before rollout; keep exploration |
| MoPPS (arXiv 2507.04632) | Beta posterior per prompt + Thompson sampling toward a target rate; discounting for staleness → our fallback |
| SEC (arXiv 2505.14970) | Non-stationary bandit over categories with absolute-advantage reward → family/repo mix, later |
| Actor-Curator (arXiv 2602.20532), Manifold Bandits (arXiv 2606.19750) | Structured, non-stationary bandits for problem selection |
| Learnability (Foster & Foerster, 2025) | p(1−p) prioritization |
| PLR (arXiv 2010.03934), ACCEL (arXiv 2203.01302), PAIRED (arXiv 2012.02096), PACE (arXiv 2605.01358) | Replay with staleness; edit levels toward the frontier; teacher as adversary; parameter-change scoring |
| Envs-FORGE (arXiv 2608.14312) | Per-seed synthesis actions toward a learning frontier (terminal tasks; +3.7 SWE-bench Verified) |
| SPADE (arXiv 2608.19197) | Environment designer with hint-based regret and memory of mastered tasks |
| Teacher–Student Curriculum Learning (arXiv 1707.00183) | Curriculum as a bandit/MDP over tasks |
| tinyBenchmarks (arXiv 2402.14992) | IRT for LLM evaluation |
(arXiv IDs not found in Nov 2026 searches were recalled from memory — verify before citing.)

### Training/runtime infrastructure we integrate with
Harbor (task format; RL integrations), SkyRL (`HarborGenerator`), Prime Intellect verifiers (`HarborTaskset`) and
prime-rl, Tinker cookbook, TRL (Harbor integration; GRPO), OpenEnv (Meta/HF; Gymnasium-style; experimental),
mini-swe-agent (bash-only agent; LiteLLM/OpenRouter models).

### Market
Vendors selling environments (e.g. Mechanize, BenchFlow, Huzzle Labs; Turing acquired by Mercor in July 2026); labs
building in-house teams. No open tool found that creates environments from real repos on demand during training.

## 2. Archive map (`archive/` — read for lessons and reusable code; do not import directly)

The prior take-home project built "bad-merge regression repair" tasks on renamed forks and ran a frontier agent on
them. New code should be written fresh against this spec; the archive is a reference.

| Path | What is there | Reuse value |
|---|---|---|
| `archive/submission/samples/bugfix3-*` | Finished Harbor tasks (S…XXXL, with "QA" stated-count twins), incl. `instruction.md`, `task.toml`, `tests/verify.py`, `tests/bugs.json` | Reference for task layout, instruction wording, verifier logic (artifact copy + stripping + per-bug AST-equality rule) |
| `archive/work/generators/f2` | acme_parse (pyparsing 3.3.3): mutant pool, bug selection, fork prep, split, validation | Pool/gating/split logic |
| `archive/work/generators/f4` | acme_dateutil (python-dateutil 4.0.0) | Same design, second library |
| `archive/work/generators/f5` | acme_markdown (Python-Markdown 3.11.2) incl. `grounding.py`, `probe/` | Grounding judge + verbatim-quote validation; probe |
| `archive/work/generators/f6` | acme_marshmallow (marshmallow 4.3.1) | Same design |
| `archive/work/generators/f7` | acme_jinja (Jinja2 3.1.6) with **agent-authored** bugs | Tier-2 unit authoring precedent |
| `archive/work/generators/f2b` | Symptom-only bug reports variant | Future instruction knob |
| `archive/work/generators/{f1,f1v2,f3,ctx,sec,port}` | Other explored families (dependency upgrade, jsonschema, context-loss epics, security hardening, Python→Go port) | Ideas for later families |
| `archive/work/tools/naturalize.py`, `equiv_check.py` | Naturalization and equivalence check | Direct reference for D-23 pipeline |
| `archive/work/tools/probe_calibration.py`, `archive/work/analysis/PROBE_CALIBRATION.md` | One-turn probe vs agent find-rate (AUROC 0.83) | Probe feature design |
| `archive/work/NOTES.md`, `archive/work/DECISIONS.md` | Chronological log and 55 decisions | Background, failure cases |
| `archive/submission-extras/analysis/` | FACTSHEET, AUDIT, runs.csv, TRACE_ANALYSIS, CASE_STUDIES | Empirical lessons (hard bug classes, over-correction, step counts) |
| `archive/frontier_coding_agents_long_horizon_research.md` | Literature notes | Background (note: its description of "Socratic-SWE" is wrong — that paper is about trace-derived agent skills) |

Known issues in the prior report (do not repeat): a claim that passing large runs took 72–107 steps (actual passing
runs: 45, 47, 72, 78, 91 steps; the 107-step run failed); two trials with verifier timeouts under load regraded
offline without disclosure; per-bug find rates misreported for two bugs. These motivated D-18 and the reporting rules
in [11](11-quality-and-reports.md).

## 3. Sources (URLs gathered Nov 2026)

Repo2RLEnv https://github.com/huggingface/Repo2RLEnv · SWE-rebench V2 https://proceedings.mlr.press/v306/badertdinov26a.html ·
SWE-Factory https://arxiv.org/html/2506.10954v2 · Multi-Docker-Eval https://arxiv.org/html/2512.06915v3 ·
SWE-Hub https://arxiv.org/html/2603.00575v1 · Self-play SWE-RL https://arxiv.org/abs/2512.18552 ·
R2E-Gym https://huggingface.co/papers/2504.07164 · SWE-sweep https://benchlm.ai/benchmarks/swe-sweep ·
Active-SWE https://arxiv.org/pdf/2608.04682 · TestExplora https://arxiv.org/html/2602.10471 ·
SWE-Mutation https://arxiv.org/abs/2605.22175 · TestSuiteBench https://arxiv.org/abs/2610.13065 ·
Online difficulty filtering https://arxiv.org/html/2504.03380v2 · GRESO https://infini-ai-lab.github.io/GRESO ·
MoPPS https://arxiv.org/html/2507.04632v5 · SEC https://arxiv.org/html/2505.14970v3 ·
Actor-Curator https://arxiv.org/abs/2602.20532 · Manifold bandits https://arxiv.org/html/2606.19750 ·
PACE https://arxiv.org/pdf/2605.01358 · Envs-FORGE https://arxiv.org/pdf/2608.14312 · SPADE https://arxiv.org/pdf/2608.19197 ·
SkyRL×Harbor https://novasky-ai.notion.site/skyrl-harbor · Harbor RL docs https://harborframework.com/docs/rl ·
TRL Harbor https://huggingface.co/docs/trl/en/harbor.md · verifiers v1 https://primeintellect.ai/blog/verifiers-v1 ·
OpenEnv https://github.com/meta-pytorch/OpenEnv · mini-swe-agent https://github.com/SWE-agent/mini-swe-agent ·
SERA-14B https://huggingface.co/allenai/SERA-14B · Qwen3.8-27B https://datanorth.ai/news/alibaba-releases-qwen3-8-27b ·
RL environment companies https://www.troveo.ai/resources/rl-environment-companies
