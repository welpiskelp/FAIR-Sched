# P5 protocol: fairness mechanisms, selection and test evaluation (R7, R8, E3, E4)

*Simulation, synthetic. Written 2026-12-05, after G0 passed (`docs/g0_report.md`) and **before any P5 validation or test result was looked at**. RL training for the sweep had started. Only its progress counters had been seen, no validation numbers. The rules below fix how configurations are chosen on validation, what is evaluated on test and how the RQ2 verdict is reached. Changes after this go in the dated Deviations list of `project_plan.md`.*

## 0. What had been seen when this was written

- All of P4. That includes the baselines' test and validation results:
  - FCFS starvation rate at τ = 20 min is about 0.51 on test;
  - delay-only PPO's total delay is about 3.6× FCFS's.
- The R8 normalization references, from the base policy on the **train** split (`results/p5/reward_refs.json`):
  - d_ref = 215.1 s/section;
  - s_ref = 10.38 (τ = 10 min), 1.237 (20 min), 0.282 (30 min).
- The P5 unit tests (`tests/test_fairness_p5.py`) on train scenarios.

## 1. Mechanisms

**R7 heuristic** (`src/fairness/heuristic.py`). A work-conserving central dispatcher. Among guard-feasible trains it moves the one with the highest urgency first:

`u_i = w_wait · W_i(t)/τ + w_den · c_i(t) + w_move · s_i(t)/τ`

- `W_i(t)` is the waiting so far;
- `c_i(t)` is the consecutive denials in the current spell;
- `s_i(t)` is the time since the train last moved.

Ties, and every decision with zero weights, follow the base policy: FCFS with the `entry_time` tie-break, the worst tie-break at G0. With zero weights the heuristic is the base policy, trace for trace (regression test).

**R8 RL** (`src/fairness/rl.py`, `rl_config.py`).
- MaskablePPO on the P3 env with the `fairness` feature set: the base features plus current spell, denials in the spell, and waiting so far.
- **Objective:** `J = mean_i(d_i)/d_ref + λ · mean_i(S_i)/s_ref(τ)`, where `S_i = Σ_spells max(0, w − τ)²/τ²`.
  - `d_i` carries the 2 h D8 penalty.
  - **R8's `W_i − τ` is read per waiting spell**, because requirements §4 defines starvation as "a waiting spell with `W_i > τ`".
  - The references come from the base policy on the train split, so `J ≈ 1 + λ` for FCFS.
- **Reward:** dense, `−100 · ΔJ`. The D8 penalty is applied at a deadlock or horizon stop. The episode return equals `−100 · J` (tested).
- **Network, budget, hyperparameters, training scenarios and evaluation schedule** are the frozen P3 values. Only the features and the reward differ (config diff test).
- **Checkpoint:** the best by mean **validation J**, the config's own objective.

## 2. E3 sweep (validation only)

| Mechanism | Grid | Runs |
|---|---|---|
| Heuristic | `w_wait, w_den, w_move ∈ {0, 1, 4}` (27 settings) × τ ∈ {10, 20, 30} min | 20 validation scenarios each |
| RL | λ ∈ {0.25, 1, 4} × τ ∈ {10, 20, 30} min, training seed 0 | best checkpoint run on the 20 validation scenarios |

Every validation run is scored with the frozen metrics:
- starvation rate at 10, 20 and 30 min;
- total delay with the 2 h D8 penalty;
- mean `d_i`;
- completion and deadlocks.

The P3/P4 baseline validation runs are the references: FCFS ×3, MDF, Khadilkar, and delay-only PPO (mean of 3 seeds).

**Compute limit.** One RL training takes about 55 min on this machine (7.7 GB RAM, two trainings at a time). So the sweep uses one training seed, and the final configurations use 3 seeds, not 5.

## 3. Selection rules (fixed now)

**Heuristic, per τ:**
1. Eligible settings meet three conditions on validation:
   - mean total delay ≤ 1.10 × the base policy's;
   - train completion ≥ the base policy's;
   - deadlocks ≤ the base policy's.
2. Choose the eligible setting with the **lowest mean starvation rate at that τ**.
3. Ties go to lower total delay, then fewer non-zero weights, then name.
4. The all-zero setting (the base policy) is always eligible. If it is chosen, the heuristic has found nothing better.

The reference here is FCFS, not PPO, because PPO's delay is so large that a bound against it would not constrain a heuristic.

**RL, per τ:**
1. Eligible λ values meet three conditions on validation:
   - mean total delay ≤ 1.10 × delay-only PPO's (mean of its 3 seeds);
   - completion ≥ PPO's;
   - deadlocks ≤ PPO's.

   These mirror the Stage 1 target.
2. Choose the eligible λ with the lowest starvation rate at that τ.
3. If no λ is eligible, choose the lowest total delay, and report that it was not eligible.

The chosen configurations are written to `results/p5/selected.json` before any test run.

## 4. E4 ablations

All ablations are at the primary τ = 20 min.

| Ablation | RL | Heuristic |
|---|---|---|
| Remove the starvation penalty | `abl_no_penalty`: fairness features, λ = 0 (mean `d_i` only) | n/a: the heuristic has no penalty |
| Remove the waiting-history features | `fair_l<λ*>_t20_basefeat`: base features, chosen λ | the chosen setting with each non-zero weight set to 0, one at a time; all zero = base policy |
| Heuristic vs RL | chosen heuristic vs chosen RL, paired | |

- Each RL ablation uses 3 training seeds and the same budget.
- The optional ablation (delay-only PPO with fairness features) is **not run**, for compute reasons.
- Components that make no difference are reported as such.

## 5. Test evaluation

- Each final configuration is run **once** on the 40 test scenarios. The final configurations are:
  - the heuristic and RL choices per τ;
  - the ablations.

  RL runs use seeds 0, 1 and 2, deterministically.
- Baseline test runs are the P3 runs (P4 cache), not rerun.
- The access is logged in `results/p5/test_access_log.csv` with the SHA-256 of this file and of `selected.json`.
- Every trace goes through the independent checker.
- Unfinished trains stay in, with the 2 h D8 penalty.

## 6. Statistics

**Unit.** The scenario. For RL, the seed values are averaged within a scenario first.
- Starvation rate: the share of trains with a spell > τ, per scenario.
- Total delay: the sum of `D_i` with the penalty.

**Comparisons.** Each comparison is a paired, per-scenario difference (policy − reference), reported with:
- the mean;
- the relative change (ratio of means − 1);
- **bootstrap 95% CIs**: B = 20,000, seed 20261204, scenarios resampled;
- a two-sided **Wilcoxon signed-rank** p-value (`src/fairness/stats.py`).

**Multiple comparisons: Holm** within each family.
- **Primary family (target).** Each chosen fairness configuration (heuristic and RL, three τ each) against delay-only PPO, on starvation at its own τ and on total delay: 12 tests.
- **Secondary family** (recommended at G0). The same configurations against FCFS `entry_time` and against MDF: 24 tests.
- **Ablation family.** Each ablation against the full configuration it ablates, on starvation (τ = 20) and total delay.

## 7. Target and RQ2 verdict

**Stage 1 target** (pre-registration §8, unchanged). A configuration meets it against a reference if all of these hold:
1. its starvation rate at its τ is **≥ 20% lower** (point estimate), and the reduction is significant (Holm-adjusted Wilcoxon p < 0.05);
2. its total delay is **≤ 1.10 ×** the reference's (point estimate of the ratio of means);
3. its pooled train completion rate is **no lower**;
4. it has **no more deadlocked runs**.

**RQ2 verdict.** This refines the reading of the target; the target itself is unchanged.
- **Supported:** at τ = 20 min, some fairness configuration meets the target against delay-only PPO **and** against FCFS (`entry_time`).
- **Partly supported:** some configuration meets the target against delay-only PPO at some τ, but the "supported" condition fails. Examples: it beats PPO but not FCFS, or it beats both only at 10 or 30 min.
- **Not supported:** no configuration meets the target against delay-only PPO at any τ.

The FCFS condition is added because delay-only PPO is a weak comparator (P3, G0 report). Beating it alone says little about whether a waiting-history term reduces starvation at bounded cost.
