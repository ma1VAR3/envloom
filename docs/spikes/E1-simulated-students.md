# E1: the difficulty model and a stub teacher on simulated students

- **Date:** 2026-12-10
- **Question:** Does `irt_v1` ([06](../06-difficulty-model.md)) recover unit difficulties and abilities, predict
  unbuilt variants and a new repository better than the baselines, stay calibrated when the world departs from
  its assumptions, and follow a student whose ability moves? Which random-walk scale `τ` should be the default?
  Is the model API usable by a teacher (Phase 2 exit, [14](../14-roadmap.md))?
- **Setup:** free and offline. Ground truth and students from `envloom.sim` ([13 §E1](../13-evaluation-plan.md#sim)),
  evaluation through `envloom.difficulty.replay.run_replay`. Runner: `envloom.sim.experiments` (`run_static`,
  `run_learning`) and `envloom.sim.curriculum` (`run_curriculum`); sweeps:
  `uv run python scripts/e1_simulated_students.py --out <dir> --seeds 3` (sections `static`, `hyper`, `misspec`,
  `tau`, `learning`, `teacher`). Seeds 1, 2, 3 (world, student and spec draws derive from the seed; model seed 0).
  Every number is mean ± sd over the three seeds. Laptop CPU (Apple silicon); a static run takes ≈ 1.4 s, a
  learning run 3–25 s.
- **Model settings:** `DifficultyConfig()` defaults except where a row says otherwise. Rows marked "default"
  already use the new `τ = 1.0` (§4).

## 1. Scenarios

**Static** (`StaticScenario`): world of 6 repos × 40 units (default `WorldConfig`: well specified, `σ_b = 1`,
`σ_ρ = 0.7`, `σ_c = 0.3`, `σ_η = 1`, load 0.3, knob effects ±0.3–0.6). The student's ability per version is
scheduled (`ScheduledCurve`, θ = −1.0, −0.4, 0.2, 0.8; 100 trainer steps between versions). Training: per version
150 random specs (1–5 units, random knobs) of the first 5 repos × 4 rollouts (≈ 2,400 rollouts, ≈ 7,000 unit
observations). Tests (time split, never observed):
- *unbuilt variants*: 60 new specs per version on the training repos × 8 rollouts (1,920 rollouts);
- *held-out repo*: 150 specs of the 6th repo × 8 rollouts at the last version, scored with 0 observations from
  that repo ("cold") and after 16 observations from it (4 specs × 4 rollouts; "warm", E2's criterion).

Each prediction is also compared with the student's true pass probability (`SimulatedStudent.pass_probability`):
"MAE vs truth" is the mean |p̂ − p| over (spec, version) pairs, "LL − oracle" the log-loss excess over predicting
the true probabilities.

**Learning** (`LearningScenario`): a `TrainingCurve` student (θ₀ = −1, gain 2, transfer 0.7) trained on uniformly
sampled specs of all 6 repos, 24 groups × 8 rollouts per version, 30 versions 10 steps apart. Every batch is
predicted before it is observed (prequential replay; the model refits on every `advance`, as in a session).
Recovery here is the RMSE of the ability gain θ_v − θ₀, filtered (right after the version's own batch) and final.
The `tau` section replaces the curve by a linear schedule with a set drift (logits per 1k steps) and version
spacing Δ, to separate the two.

## 2. Recovery and calibration (static, default settings)

| metric | value |
|---|---|
| units observed | 200 |
| corr(b̂, b) | 0.948 ± 0.010 |
| slope of b̂ on b | 0.865 ± 0.037 (prior shrinkage: units have ~35 observations each) |
| RMSE of θ_v − θ₀ | 0.129 ± 0.052 |
| RMSE of θ_v (location aligned by mean b offset) | 0.114 ± 0.044 |
| MAE vs true p, unbuilt variants | 0.039 ± 0.007 |
| MAE vs true p, held-out repo, 0 / 16 obs | 0.074 ± 0.004 / 0.084 ± 0.006 |

| predictor | LL unbuilt | Brier unbuilt | ECE unbuilt | LL held-out (0 obs) | ECE held-out (0 obs) | LL held-out (16 obs) | ECE held-out (16 obs) | zero-variance group acc. |
|---|---|---|---|---|---|---|---|---|
| **irt** | **0.353 ± 0.083** | **0.114 ± 0.030** | 0.021 ± 0.007 | **0.481 ± 0.032** | **0.032 ± 0.017** | **0.489 ± 0.024** | **0.053 ± 0.021** | **0.824 ± 0.023** |
| logistic on n | 0.450 ± 0.087 | 0.143 ± 0.033 | 0.024 ± 0.004 | 0.559 ± 0.034 | 0.100 ± 0.015 | 0.559 ± 0.033 | 0.099 ± 0.014 | 0.629 ± 0.019 |
| empirical rate | 0.490 ± 0.071 | 0.156 ± 0.031 | 0.008 ± 0.004 | 0.614 ± 0.030 | 0.087 ± 0.011 | 0.614 ± 0.030 | 0.087 ± 0.012 | 0.539 ± 0.129 |
| Beta (MoPPS) | 0.693 | 0.250 | 0.304 ± 0.050 | 0.693 | 0.219 ± 0.039 | 0.693 | 0.219 ± 0.039 | 0.539 ± 0.129 |
| oracle (true p) | 0.343 ± 0.082 | | | 0.450 ± 0.031 | | 0.450 ± 0.031 | | |

- On unbuilt variants the IRT model is within 0.010 nats of the oracle; the baselines are 0.10–0.34 nats worse
  (per-task baselines know nothing about a new unit set; the empirical rate is calibrated on average, hence its low
  ECE, but not discriminative).
- **E2 criterion on simulation:** a held-out repository is predicted with ECE 0.032 from the feature prior alone
  and 0.053 after 16 observations (both ≤ 0.1). With only 4 tasks behind the 16 observations, the update of the
  repo offset is noisy: over 12 seeds the MAE vs truth goes 0.091 → 0.080 with 16 observations (better in 7/12)
  and → 0.064 with 64 observations (better in 11/12). E2 should spread its first observations over many tasks.

## 3. Sensitivity

### 3.1 Hyperparameters (static scenario, one at a time)

| setting | corr b | slope b | RMSE Δθ | LL unbuilt | LL - oracle | ECE unbuilt | MAE vs truth | ECE held-out (16 obs) | MAE held-out |
|---|---|---|---|---|---|---|---|---|---|
| default | 0.948 ± 0.010 | 0.865 ± 0.037 | 0.129 ± 0.052 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.007 | 0.039 ± 0.007 | 0.053 ± 0.021 | 0.084 ± 0.006 |
| tau=0.05 | 0.944 ± 0.010 | 0.846 ± 0.028 | 1.184 ± 0.014 | 0.371 ± 0.092 | 0.028 ± 0.009 | 0.023 ± 0.010 | 0.066 ± 0.014 | 0.070 ± 0.035 | 0.092 ± 0.019 |
| tau=0.25 | 0.947 ± 0.009 | 0.854 ± 0.033 | 0.522 ± 0.070 | 0.355 ± 0.085 | 0.012 ± 0.003 | 0.020 ± 0.003 | 0.043 ± 0.007 | 0.061 ± 0.024 | 0.086 ± 0.009 |
| tau=0.5 | 0.947 ± 0.009 | 0.862 ± 0.036 | 0.196 ± 0.098 | 0.353 ± 0.084 | 0.010 ± 0.001 | 0.021 ± 0.006 | 0.039 ± 0.006 | 0.054 ± 0.024 | 0.085 ± 0.007 |
| tau=2.0 | 0.947 ± 0.010 | 0.867 ± 0.038 | 0.133 ± 0.068 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.022 ± 0.007 | 0.039 ± 0.007 | 0.052 ± 0.022 | 0.084 ± 0.006 |
| tau=4.0 | 0.947 ± 0.010 | 0.867 ± 0.038 | 0.136 ± 0.075 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.022 ± 0.007 | 0.039 ± 0.007 | 0.052 ± 0.021 | 0.084 ± 0.006 |
| b_sd=0.5 | 0.931 ± 0.008 | 0.728 ± 0.048 | 0.154 ± 0.069 | 0.356 ± 0.083 | 0.014 ± 0.000 | 0.017 ± 0.002 | 0.044 ± 0.007 | 0.058 ± 0.022 | 0.089 ± 0.011 |
| b_sd=2.0 | 0.942 ± 0.008 | 0.956 ± 0.033 | 0.122 ± 0.053 | 0.353 ± 0.084 | 0.010 ± 0.001 | 0.019 ± 0.006 | 0.039 ± 0.008 | 0.054 ± 0.023 | 0.084 ± 0.005 |
| rollout_sd=0.0 | 0.947 ± 0.008 | 0.754 ± 0.034 | 0.215 ± 0.091 | 0.361 ± 0.086 | 0.018 ± 0.004 | 0.039 ± 0.011 | 0.044 ± 0.008 | 0.070 ± 0.040 | 0.091 ± 0.016 |
| rollout_sd=0.5 | 0.947 ± 0.009 | 0.786 ± 0.034 | 0.180 ± 0.081 | 0.356 ± 0.085 | 0.013 ± 0.002 | 0.028 ± 0.013 | 0.040 ± 0.007 | 0.065 ± 0.031 | 0.088 ± 0.012 |
| rollout_sd=1.5 | 0.947 ± 0.010 | 0.959 ± 0.043 | 0.151 ± 0.103 | 0.355 ± 0.082 | 0.012 ± 0.002 | 0.022 ± 0.009 | 0.044 ± 0.008 | 0.050 ± 0.013 | 0.086 ± 0.011 |
| task_sd=0.0 | 0.948 ± 0.009 | 0.863 ± 0.038 | 0.131 ± 0.050 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.022 ± 0.008 | 0.039 ± 0.007 | 0.058 ± 0.019 | 0.086 ± 0.007 |
| task_sd=0.6 | 0.947 ± 0.010 | 0.873 ± 0.037 | 0.126 ± 0.054 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.003 | 0.040 ± 0.007 | 0.047 ± 0.019 | 0.082 ± 0.005 |
| quadrature_nodes=4 | 0.947 ± 0.010 | 0.866 ± 0.037 | 0.130 ± 0.052 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.007 | 0.039 ± 0.007 | 0.056 ± 0.017 | 0.085 ± 0.006 |
| quadrature_nodes=8 | 0.948 ± 0.010 | 0.865 ± 0.037 | 0.129 ± 0.052 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.007 | 0.039 ± 0.007 | 0.053 ± 0.021 | 0.084 ± 0.006 |
| quadrature_nodes=32 | 0.948 ± 0.010 | 0.865 ± 0.037 | 0.129 ± 0.052 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.007 | 0.039 ± 0.007 | 0.053 ± 0.021 | 0.084 ± 0.006 |

- `τ` matters most: at the old default 0.05 the ability chain cannot move (θ differences are off by 1.18 logits,
  MAE vs truth 0.066 instead of 0.039). Everything ≥ 0.5 is equivalent here (versions are 100 steps apart).
- `b_sd = 0.5` over-shrinks difficulties (slope 0.73); 1.0–2.0 are equivalent. Keep 1.0.
- Ignoring the rollout effect (`rollout_sd = 0`) or underestimating it costs calibration (ECE 0.039 vs 0.021) and
  shrinks b̂; overestimating it (1.5) is harmless. Keep 1.0.
- `task_sd` 0–0.6 and **quadrature nodes 4–32 make no measurable difference**: 4–8 nodes would do (relevant for
  refit time, §7).

### 3.2 Misspecified worlds and students

| setting | corr b | slope b | RMSE Δθ | LL unbuilt | LL - oracle | ECE unbuilt | MAE vs truth | ECE held-out (16 obs) | MAE held-out |
|---|---|---|---|---|---|---|---|---|---|
| well specified | 0.948 ± 0.010 | 0.865 ± 0.037 | 0.129 ± 0.052 | 0.353 ± 0.083 | 0.010 ± 0.001 | 0.021 ± 0.007 | 0.039 ± 0.007 | 0.053 ± 0.021 | 0.084 ± 0.006 |
| 2PL a_u, sd 0.3 | 0.937 ± 0.018 | 0.874 ± 0.043 | 0.106 ± 0.008 | 0.350 ± 0.085 | 0.011 ± 0.001 | 0.016 ± 0.004 | 0.040 ± 0.006 | 0.057 ± 0.019 | 0.086 ± 0.019 |
| 2PL a_u, sd 0.6 | 0.904 ± 0.025 | 0.883 ± 0.064 | 0.149 ± 0.020 | 0.345 ± 0.072 | 0.014 ± 0.003 | 0.018 ± 0.005 | 0.045 ± 0.006 | 0.066 ± 0.032 | 0.094 ± 0.030 |
| interactions sd 0.5 | 0.946 ± 0.008 | 0.855 ± 0.028 | 0.134 ± 0.034 | 0.355 ± 0.084 | 0.016 ± 0.001 | 0.018 ± 0.008 | 0.045 ± 0.008 | 0.061 ± 0.024 | 0.091 ± 0.006 |
| interactions sd 1.0 | 0.939 ± 0.010 | 0.828 ± 0.042 | 0.135 ± 0.035 | 0.356 ± 0.079 | 0.024 ± 0.001 | 0.016 ± 0.004 | 0.058 ± 0.010 | 0.065 ± 0.046 | 0.107 ± 0.016 |
| nonlinear feature 0.3 | 0.944 ± 0.011 | 0.837 ± 0.051 | 0.085 ± 0.043 | 0.323 ± 0.072 | 0.009 ± 0.001 | 0.016 ± 0.008 | 0.035 ± 0.008 | 0.055 ± 0.018 | 0.080 ± 0.004 |
| load linear | 0.946 ± 0.010 | 0.866 ± 0.036 | 0.116 ± 0.058 | 0.313 ± 0.075 | 0.011 ± 0.004 | 0.019 ± 0.004 | 0.034 ± 0.007 | 0.056 ± 0.005 | 0.067 ± 0.014 |
| load sqrt | 0.949 ± 0.009 | 0.873 ± 0.028 | 0.129 ± 0.044 | 0.365 ± 0.085 | 0.011 ± 0.002 | 0.020 ± 0.006 | 0.040 ± 0.006 | 0.055 ± 0.017 | 0.087 ± 0.005 |
| 3 skills, sd 0.7 | 0.936 ± 0.021 | 0.836 ± 0.055 | 0.115 ± 0.064 | 0.327 ± 0.092 | 0.008 ± 0.003 | 0.020 ± 0.002 | 0.036 ± 0.008 | 0.053 ± 0.014 | 0.081 ± 0.008 |
| per-repo ability sd 0.5 | 0.894 ± 0.026 | 0.975 ± 0.089 | 0.114 ± 0.018 | 0.357 ± 0.059 | 0.012 ± 0.003 | 0.017 ± 0.004 | 0.039 ± 0.006 | 0.046 ± 0.025 | 0.078 ± 0.013 |
| random walk sd 0.3/version | 0.949 ± 0.011 | 0.863 ± 0.037 | 0.141 ± 0.062 | 0.361 ± 0.072 | 0.009 ± 0.001 | 0.019 ± 0.005 | 0.039 ± 0.005 | 0.062 ± 0.034 | 0.090 ± 0.015 |

Calibration on unbuilt variants stays at ECE ≤ 0.02 and held-out ECE ≤ 0.07 under every departure tried;
recovery degrades gracefully: 2PL discriminations (sd 0.6) cost 0.04 in corr(b); strong pairwise interactions
(sd 1.0) cost the most predictive accuracy (LL − oracle 0.024, MAE 0.058); per-repo ability offsets (sd 0.5) are
absorbed into the repo offsets ρ (corr(b) 0.89 because b̂ then contains the ability offset, but predictions are
unaffected). Three skills with offsets sd 0.7 did not hurt at this data size. A linear or square-root load instead of `log n` did not hurt calibration (λ absorbs most of it).

## 4. Random-walk scale τ vs drift and version spacing

Cells: log-loss excess over the oracle (prequential, nats) / RMSE of the final θ_v − θ₀ estimates. 25 versions,
24 groups × 8 rollouts per version, linear true ability.

| drift, spacing | change / version | τ=0.05 | τ=0.25 | τ=0.5 | τ=1.0 | τ=2.0 | τ=4.0 |
|---|---|---|---|---|---|---|---|
| 0 per 1k, Δ = 1 | 0.000 | 0.017 / 0.01 | 0.017 / 0.02 | 0.017 / 0.03 | 0.017 / 0.05 | 0.017 / 0.09 | 0.017 / 0.12 |
| 0 per 1k, Δ = 10 | 0.000 | 0.017 / 0.01 | 0.017 / 0.04 | 0.017 / 0.07 | 0.017 / 0.11 | 0.017 / 0.15 | 0.017 / 0.19 |
| 0 per 1k, Δ = 100 | 0.000 | 0.017 / 0.03 | 0.017 / 0.10 | 0.017 / 0.13 | 0.017 / 0.18 | 0.018 / 0.21 | 0.027 / 0.23 |
| 1 per 1k, Δ = 1 | 0.001 | 0.016 / 0.01 | 0.016 / 0.01 | 0.016 / 0.02 | 0.016 / 0.05 | 0.017 / 0.08 | 0.017 / 0.12 |
| 1 per 1k, Δ = 10 | 0.010 | 0.017 / 0.10 | 0.017 / 0.05 | 0.017 / 0.07 | 0.017 / 0.11 | 0.017 / 0.16 | 0.017 / 0.20 |
| 1 per 1k, Δ = 100 | 0.100 | 0.039 / 0.85 | 0.023 / 0.14 | 0.021 / 0.14 | 0.021 / 0.19 | 0.021 / 0.23 | 0.027 / 0.25 |
| 3 per 1k, Δ = 1 | 0.003 | 0.016 / 0.03 | 0.016 / 0.02 | 0.016 / 0.03 | 0.016 / 0.05 | 0.017 / 0.08 | 0.017 / 0.12 |
| 3 per 1k, Δ = 10 | 0.030 | 0.019 / 0.33 | 0.018 / 0.16 | 0.018 / 0.07 | 0.017 / 0.10 | 0.018 / 0.16 | 0.018 / 0.21 |
| 6 per 1k, Δ = 1 | 0.006 | 0.017 / 0.06 | 0.017 / 0.05 | 0.017 / 0.04 | 0.017 / 0.05 | 0.017 / 0.08 | 0.017 / 0.12 |
| 6 per 1k, Δ = 10 | 0.060 | 0.027 / 0.68 | 0.023 / 0.36 | 0.021 / 0.15 | 0.019 / 0.11 | 0.019 / 0.17 | 0.019 / 0.22 |

(Combinations whose total gain would exceed 3 logits were skipped. Full per-row metrics, including ECE and the
filtered tracking error, are in the script output.)

- **Too small is costly, too large is cheap.** When the ability moves more per version than the chain allows
  (`τ·sqrt(Δ/1000)` well below the change per version), the model pins θ to old versions: at τ = 0.05 the final
  θ error is 0.33–0.85 logits and predictions lose 0.01–0.02 nats. A large τ only decouples the versions: θ
  estimates get noisier (≈ 0.2 logits at τ = 4) and predictions barely change (≤ 0.01 nats; ECE up by ≤ 0.02
  at Δ = 100 without drift).
- RL on the training distribution plausibly moves the ability by 1–5 logits per 1k steps (e.g. a pass rate going
  from 25% to 45% in ~300 steps), with versions 1–100 steps apart. **τ = 1.0** is within 0.002 nats of the best τ
  in every cell and its worst θ error is 0.19 logits; τ = 0.5 is as good unless drift × spacing is large; τ ≥ 2
  adds noise for nothing.

## 5. Learning student (TrainingCurve, prequential)

| setting | drift / 1k steps | LL (prequential) | LL - oracle | ECE | MAE vs truth | RMSE Δθ filtered | RMSE Δθ final |
|---|---|---|---|---|---|---|---|
| fast (scale 150), tau=0.05 | 5.746 ± 0.302 | 0.365 ± 0.059 | 0.030 ± 0.008 | 0.040 ± 0.015 | 0.063 ± 0.011 | 0.965 ± 0.225 | 0.832 ± 0.047 |
| fast (scale 150), tau=0.25 | 5.746 ± 0.302 | 0.358 ± 0.056 | 0.023 ± 0.006 | 0.028 ± 0.010 | 0.054 ± 0.008 | 0.725 ± 0.316 | 0.424 ± 0.062 |
| fast (scale 150), tau=0.5 | 5.746 ± 0.302 | 0.355 ± 0.055 | 0.020 ± 0.005 | 0.017 ± 0.008 | 0.050 ± 0.006 | 0.429 ± 0.276 | 0.190 ± 0.095 |
| fast (scale 150), tau=1.0 | 5.746 ± 0.302 | 0.354 ± 0.054 | 0.019 ± 0.004 | 0.013 ± 0.005 | 0.048 ± 0.006 | 0.322 ± 0.272 | 0.110 ± 0.071 |
| fast (scale 150), tau=2.0 | 5.746 ± 0.302 | 0.354 ± 0.054 | 0.019 ± 0.004 | 0.011 ± 0.002 | 0.048 ± 0.006 | 0.317 ± 0.203 | 0.168 ± 0.018 |
| fast (scale 150), tau=4.0 | 5.746 ± 0.302 | 0.354 ± 0.054 | 0.019 ± 0.004 | 0.012 ± 0.005 | 0.048 ± 0.006 | 0.322 ± 0.154 | 0.218 ± 0.005 |
| slow (scale 1500), tau=0.05 | 0.821 ± 0.121 | 0.246 ± 0.041 | 0.015 ± 0.003 | 0.009 ± 0.001 | 0.035 ± 0.004 | 0.244 ± 0.157 | 0.087 ± 0.019 |
| slow (scale 1500), tau=0.25 | 0.821 ± 0.121 | 0.246 ± 0.041 | 0.015 ± 0.002 | 0.010 ± 0.001 | 0.035 ± 0.004 | 0.295 ± 0.142 | 0.039 ± 0.013 |
| slow (scale 1500), tau=0.5 | 0.821 ± 0.121 | 0.246 ± 0.041 | 0.015 ± 0.002 | 0.011 ± 0.001 | 0.035 ± 0.004 | 0.287 ± 0.181 | 0.063 ± 0.042 |
| slow (scale 1500), tau=1.0 | 0.821 ± 0.121 | 0.246 ± 0.041 | 0.015 ± 0.003 | 0.011 ± 0.001 | 0.035 ± 0.004 | 0.327 ± 0.147 | 0.110 ± 0.048 |
| slow (scale 1500), tau=2.0 | 0.821 ± 0.121 | 0.246 ± 0.041 | 0.015 ± 0.003 | 0.012 ± 0.002 | 0.036 ± 0.004 | 0.335 ± 0.114 | 0.146 ± 0.050 |
| slow (scale 1500), tau=4.0 | 0.821 ± 0.121 | 0.247 ± 0.041 | 0.016 ± 0.003 | 0.014 ± 0.002 | 0.037 ± 0.004 | 0.342 ± 0.103 | 0.191 ± 0.051 |

At the default tau:

| predictor | LL | Brier | ECE | ZV-group acc. |
|---|---|---|---|---|
| fast (scale 150): irt | 0.354 ± 0.054 | 0.112 ± 0.019 | 0.013 ± 0.005 | 0.804 ± 0.024 |
| fast (scale 150): logistic_n | 0.450 ± 0.066 | 0.144 ± 0.025 | 0.062 ± 0.020 | 0.700 ± 0.022 |
| fast (scale 150): empirical | 0.503 ± 0.062 | 0.161 ± 0.027 | 0.061 ± 0.025 | 0.533 ± 0.079 |
| fast (scale 150): beta | 0.693 ± 0.001 | 0.250 ± 0.000 | 0.305 ± 0.045 | 0.526 ± 0.080 |
| slow (scale 1500): irt | 0.246 ± 0.041 | 0.075 ± 0.014 | 0.011 ± 0.001 | 0.821 ± 0.010 |
| slow (scale 1500): logistic_n | 0.312 ± 0.050 | 0.093 ± 0.016 | 0.025 ± 0.003 | 0.714 ± 0.038 |
| slow (scale 1500): empirical | 0.361 ± 0.050 | 0.104 ± 0.019 | 0.023 ± 0.007 | 0.381 ± 0.055 |
| slow (scale 1500): beta | 0.693 ± 0.001 | 0.250 ± 0.000 | 0.388 ± 0.024 | 0.364 ± 0.058 |

The old default fails on a fast learner (θ error 0.83 logits, log-loss excess 0.030 vs 0.019, ECE 0.040 vs
0.013); from τ = 1 on, predictions are as good as they get (0.019 nats from the oracle) and θ is tracked within
0.11 logits. On the slow learner (0.8 logits per 1k steps) every τ predicts equally well. Against the baselines the
model is 0.10 (fast) and 0.07 (slow) nats better than logistic-on-n and anticipates zero-variance groups 80–82% of
the time (baselines 36–71%). The filtered (online) θ error of ≈ 0.3 logits is the online update's noise on one
batch of 24 groups; the refit on the next `advance` reduces it (final column).

## 6. Stub teacher vs uniform sampling

`run_curriculum` on a synthetic workspace (`create_synthetic_workspace`, 6 repos × 40 units): 30 proposals of 16
groups × 8 rollouts (3,840 rollouts per arm); candidates are 128 random specs per proposal from the workspace's
pools (1–5 units, default knobs); the band arm draws one `model.sample(rng)` per proposal, keeps candidates whose
sampled pass probability is in `teacher.band = [0.25, 0.75]` and fills from the nearest; the model is
`ws.difficulty_model()` (online update per batch, refit on every `advance`, Δ = 10 steps). Student: `TrainingCurve`
(θ₀ = −1, gain 2, scale 150, transfer 0.7). Two pools: the default (`b0 = 0`) and a hard one (`b0 = 1`).

| world: strategy | rollouts | zero-variance groups | all fail | all pass | true p in band | mean true p | true θ gain |
|---|---|---|---|---|---|---|---|
| 6 repos x 40 units, b0 = 0: uniform | 3840 | 0.483 ± 0.094 | 0.469 ± 0.101 | 0.013 ± 0.007 | 0.253 ± 0.076 | 0.186 ± 0.052 | 1.412 ± 0.133 |
| 6 repos x 40 units, b0 = 0: band | 3840 | 0.101 ± 0.043 | 0.081 ± 0.037 | 0.021 ± 0.010 | 0.751 ± 0.024 | 0.435 ± 0.015 | 1.767 ± 0.024 |
| 6 repos x 40 units, b0 = 1 (hard pool): uniform | 3840 | 0.707 ± 0.073 | 0.704 ± 0.073 | 0.003 ± 0.001 | 0.110 ± 0.045 | 0.086 ± 0.029 | 1.000 ± 0.167 |
| 6 repos x 40 units, b0 = 1 (hard pool): band | 3840 | 0.149 ± 0.026 | 0.138 ± 0.027 | 0.011 ± 0.005 | 0.648 ± 0.056 | 0.364 ± 0.019 | 1.740 ± 0.016 |

At equal rollout budget the stub teacher cuts zero-variance groups from 48% to 10% (default pool) and from 71% to
15% (hard pool), puts 65–75% of its proposals truly inside the band (uniform: 11–25%) and, because the simulated
student learns from mixed groups only, the student gains 1.77 vs 1.41 logits (1.74 vs 1.00 on the hard pool).

## 7. Refit time at scale

Store as in `tests/difficulty/test_slow.py` (10⁵ units, 100 repos, 10 versions), cold refit from priors, laptop
CPU, measured 2026-12-10 after the sweeps (no concurrent load):

| unit observations | 16 nodes | 8 nodes | 4 nodes |
|---|---|---|---|
| 10⁶, cold (iterations) / warm | 23.4 s (49) / 2.3 s | 12.8 s (58) / 1.2 s | 8.2 s (48) / 0.8 s |
| 10⁷, cold | ≈ 236 s (difficulty stream, 69 it) | 126 s (69 it; partly concurrent with the test suite), warm 9.6 s, peak RSS 3.8 GB | |

The final NLL per observation is identical to 4 decimals at 8 and 16 nodes, and E1 (§3.1) shows no difference in
recovery or calibration between 4 and 32 nodes. The default `difficulty.quadrature_nodes` is therefore lowered to
**8** [DEFAULT], which halves refits and predictions. The 60 s target for a cold refit at 10⁷ observations is still
missed; warm (periodic) refits meet it. Remaining options (open): float32 kernels, a coarse-to-fine refit (4
nodes, then a short 8-node polish), or a probability-space product for binary outcomes. (The sweeps above ran
with 16 nodes; the `quadrature_nodes` rows show 8 nodes give the same numbers.)

## 8. Recommendations

1. **`difficulty.priors.tau_per_1k_steps = 1.0`** (was 0.05) [DEFAULT]: the old value pins every version's ability
   to the first one's whenever versions are more than a few steps apart (§3.1, §4, §5); 1.0 is near-optimal for
   drifts of 0–6 logits per 1k steps and version spacings of 1–100 steps, and errs on the cheap side.
2. **`difficulty.quadrature_nodes = 8`** (was 16) [DEFAULT]: no measurable loss, half the cost (§3.1, §7).
3. Keep `b_sd = 1.0`, `rollout_sd = 1.0`, `task_sd = 0.3`, `repo_sd = 0.7`: they sit in the flat region; do not set
   `rollout_sd` below ≈ 1 (under-dispersion hurts calibration, over-dispersion does not).
4. The model is robust to the misspecifications tried; the largest loss comes from strong pairwise unit
   interactions (sd 1.0), the natural next model feature if E2 shows interaction-like misfit (2PL second).
5. E2 should spread a new repository's first observations over many tasks (16 rollouts on 4 tasks barely move
   the repo offset; 64 clearly help).
6. The model API (`predict`, `sample(rng).pass_probability`, `observe`, `advance`, refits, `model_updated`
   events) is sufficient for a teacher: the stub loop needs nothing else. For Phase 3, a vectorized
   posterior-sample query would help score 20× n candidates per proposal.
