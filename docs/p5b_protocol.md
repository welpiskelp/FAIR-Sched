# P5b protocol: fairness-aware RL v2 (follow-up to G1)

*Simulation, synthetic. Written 2026-12-05, after the G1 report (`docs/g1_report.md`) and before any P5b training, validation selection or test run. Requested by the project owner: "make the fairness aware RL perform better". The G1 results and verdict stay as recorded. P5b is reported as a dated addendum, with its own selection and its own single test evaluation. Changes after this go in the Deviations list of `project_plan.md`.*

## 0. What is known, and the leakage it implies

- P5 test results showed that the R8 RL stalls and has 3.2× FCFS's total delay. **This motivates P5b, so the test set is no longer untouched for this question.**
- The specific failure was diagnosed on **validation only**, on val-000 and val-001 with the P5 τ = 20 seed-1 model. The deterministic policy keeps choosing "end epoch" while trains are feasible: nothing moved after hour 44, and the run reached the horizon at about 102 h.
- Validation checks made while writing this, all on validation scenarios:
  - **The liveness mask alone** (§1) turns those two runs into completed runs. Total delay is still about 2.3× FCFS's.
  - **The warm-started policy before PPO** (§1) is close to FCFS on 4 validation scenarios: total delay +1%, starvation at 20 min 0.556 vs 0.515.

The P5b result is therefore a follow-up with a disclosed second look at the test set, not a fresh confirmatory test.

## 1. Changes (v2), applied identically to the fairness-aware RL and to a new delay-only PPO v2

1. **Liveness mask** (`RailDispatchEnv(liveness_s=600)`). The "end epoch" action is masked while a feasible train exists and nothing has moved on the line for 600 s. The policy must then move a feasible train of its own choice. It applies in training, validation and test. It is a policy-side constraint: the simulator and guard are unchanged.
2. **FCFS warm start** (`src/fairness/warmstart.py`).
   - Before PPO, the actor is fitted to FCFS (`entry_time`) decisions by masked cross-entropy, and the critic to the discounted return of the config's own reward along the FCFS trajectories.
   - Data: 53,320 states, every 4th step of FCFS on the 40 **train** scenarios.
   - Training: 4 epochs, Adam 1e-3, batch 256.
   - The warm-started model is evaluated on validation as the **timestep-0 checkpoint**, so checkpoint selection can keep it.
3. **Unchanged:** network, PPO hyperparameters, the 1M-step budget, the train-split episodes, the 200k-step validation schedule, the reward definitions (R8 objective; delay reward for v2 delay-only), the features, and the normalization references.

## 2. Configurations and training

| Round | Trainings |
|---|---|
| A | `v2_fair_l{0.25, 1, 4}_t20` (seed 0); `v2_delay` (seeds 0, 1, 2) |
| B | the chosen `v2_fair` λ, seeds 1 and 2 |

Only τ = 20 min (the primary τ) is run, for compute reasons.

Checkpoint selection is by validation J for `v2_fair` and by mean validation total delay for `v2_delay`, as in P5 and P3.

## 3. Choosing λ (validation only)

1. Eligible λ meet three conditions against FCFS `entry_time` on the 20 validation scenarios:
   - mean total delay ≤ 1.10× FCFS's;
   - completion ≥ FCFS's;
   - deadlocks ≤ FCFS's.
2. Choose the eligible λ with the lowest starvation rate at 20 min. Ties go to lower total delay.
3. If none is eligible, choose the lowest total delay, and report it as not eligible.

The choice is written to `results/p5b/selected.json` before any test run.

## 4. Test evaluation (once, logged)

Each group runs on the 40 test scenarios. Access is logged in `results/p5b/test_access_log.csv` with the SHA-256 of this file and of `selected.json`.

| Group | Members | Role |
|---|---|---|
| `v2_fair` | chosen λ, seeds 0–2 | the P5b method |
| `v2_delay` | seeds 0–2 | like-for-like delay-only comparator |
| `ppo_live` | P3 delay-only PPO + liveness mask, no retraining | attribution |
| `rl_t20_live` | P5 R8 τ = 20 + liveness mask, no retraining | attribution |

Baselines and the P5 groups are reused, not rerun.

## 5. Statistics and verdict

**Statistics:** as P5 (protocol §6): paired, scenario-level; bootstrap 95% CIs (B = 20,000); Wilcoxon signed-rank; Holm.
- **Primary family:** `v2_fair` against `v2_delay`, FCFS `entry_time`, MDF and the P3 delay-only PPO, on starvation at 20 min and on total delay (8 tests).
- **Attribution family:**
  - P5 RL → + mask;
  - + mask → v2 (warm start and retraining);
  - P3 PPO → + mask → v2 delay-only;
  - v2_fair vs the R7 heuristic.

**Target conditions:** as P5 §7, at τ = 20 min.

**Addendum verdict on RQ2 (P5b):**
- **Supported:** `v2_fair` meets the target against `v2_delay` **and** against FCFS `entry_time`.
- **Partly supported:** it meets the target against `v2_delay` or against the P3 delay-only PPO, but not against FCFS.
- **Not supported:** otherwise.

This does not replace the G1 verdict. It is reported next to it.
