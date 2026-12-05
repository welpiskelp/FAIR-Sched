# G1 addendum (P5b): fairness-aware RL v2

*Simulation, synthetic. 2026-12-05. Protocol: `docs/p5b_protocol.md` (commit `4cb22b3`, before any P5b training, selection or test run). Results: `results/p5b/`. **The G1 verdict (`docs/g1_report.md`) is unchanged.** P5b is a disclosed second look at the test set (protocol §0).*

**Addendum verdict on RQ2 (P5b rule): not supported.**
- **The fixes made the RL a usable dispatcher.** Total delay fell from 3.2× to 0.99× FCFS's, every test run completed, and starvation at 20 min fell from 0.637 to 0.546.
- **All of the gain comes from imitating FCFS, none from RL training or the fairness reward:**
  - every model's selected checkpoint is the warm-started policy at timestep 0;
  - the fairness-aware and delay-only v2 policies are indistinguishable;
  - both starve **more** trains than FCFS (+6.4%).

## 1. What was run

- **v2 changes** (protocol §1):
  - a liveness mask: "end epoch" is masked after 600 s without any movement while a train is feasible;
  - an FCFS warm start: behaviour cloning of the actor and regression of the critic, on 53,320 states from the 40 train scenarios. Imitation accuracy was 90% for every model.
- **Unchanged:** the frozen PPO budget, network and hyperparameters.
- **Trainings** (all 1M steps):
  - `v2_fair_l{0.25, 1, 4}_t20`, seed 0;
  - `v2_delay`, seeds 0–2;
  - the chosen `v2_fair_l0.25_t20`, seeds 1 and 2.
- **λ choice** (validation, 16:31 UTC): all three λ were eligible. λ = 0.25 was chosen. Its validation starvation equals λ = 1's to four decimals (0.5327), and its total delay is lower.
- **Test:** one evaluation at 17:36 UTC (`results/p5b/test_access_log.csv`, protocol hash `45df49b…`, the committed file). 480 runs, **0 checker failures, 0 deadlocks**.

**Checkpoint selection.** For **all 8 models** the best validation checkpoint is **timestep 0**, the warm-started policy (`results/p5/rl/v2_*/seed*/eval.csv`). PPO fine-tuning with the frozen settings never beat the warm start: no later checkpoint of any model scored better on validation. At 1M steps, 0–20 of the 20 validation runs still finished, and mean total delay reached 433–4,519 h against about 121 h at timestep 0. The evaluated v2 policies are therefore FCFS imitations with a fairness or delay value head. PPO did not move them.

## 2. Test results (40 scenarios; total delay with the 2 h D8 penalty)

| Policy | Total delay (h) | Starved, 10 min | Starved, 20 min | Starved, 30 min | Completion | Horizon runs |
|---|---|---|---|---|---|---|
| FCFS `entry_time` | 127.9 | 0.763 | 0.513 | 0.325 | 1.000 | 0/40 |
| MDF | 125.1 | 0.758 | 0.553 | 0.383 | 1.000 | 0/40 |
| R7 heuristic (τ = 20) | 128.5 | 0.762 | 0.515 | 0.328 | 1.000 | 0/40 |
| Delay-only PPO (P3) | 458.3 | 0.789 | 0.606 | 0.470 | 0.957 | 7/120 |
| R8 RL (P5, τ = 20) | 413.6 | 0.775 | 0.637 | 0.522 | 0.966 | 37/120 |
| P3 PPO + liveness mask | 335.3 | 0.786 | 0.602 | 0.465 | 0.986 | 4/120 |
| P5 R8 + liveness mask | 304.7 | 0.776 | 0.638 | 0.523 | 0.997 | 2/120 |
| **v2 delay-only** | 126.4 | 0.764 | 0.543 | 0.376 | 1.000 | 0/120 |
| **v2 fairness-aware (λ = 0.25)** | **126.8** | 0.761 | **0.546** | 0.377 | 1.000 | 0/120 |

**Stage 1 target at τ = 20 min for v2 fairness-aware RL** (`targets.csv`; Holm over 8 tests):

| Reference | Starvation change | Total delay ratio | Meets target |
|---|---|---|---|
| v2 delay-only (like-for-like) | +0.5% (p = 0.65) | 1.003 | no |
| FCFS `entry_time` | **+6.4%** (p < 0.001) | 0.992 | no |
| MDF | −1.3% (p = 0.65) | 1.014 | no |
| delay-only PPO (P3) | −9.9% (p < 0.001) | 0.277 | no (< 20%) |

## 3. Attribution (test, Holm within the family; `attribution.csv`)

| Step | Starvation (20 min) | Total delay |
|---|---|---|
| P5 R8 → + liveness mask | +0.1 pts (n.s.) | ×0.74 (p < 0.001) |
| + liveness → v2 (warm start; checkpoint 0 kept) | −9.2 pts (p < 0.001) | ×0.42 (p < 0.001) |
| P3 PPO → + liveness mask | −0.4 pts (n.s.) | ×0.73 (n.s. after Holm) |
| PPO + liveness → v2 delay-only | −5.9 pts (p < 0.001) | ×0.38 (p < 0.001) |
| v2 fairness-aware vs R7 heuristic | +3.1 pts (p < 0.001) | ×0.99 (n.s.) |

**How to read it:**
- **The liveness mask** removes most stalls and cuts delay by about a quarter, but it does not change starvation. It is not a full guarantee: a policy can still move one train every 10 min while the rest wait, and 6 of the 240 masked runs still reached the horizon.
- **The warm start** brings both RL variants to FCFS-level delay.
- **The imitation is imperfect:** about 10% of FCFS's choices are not matched. FCFS orders by the time a train became ready, which the observation does not contain. This costs 3 points of starvation against FCFS and the heuristic.
- **The fairness reward and the waiting features add nothing measurable** on top of the imitation (v2 fair vs v2 delay: +0.3 pts, n.s.). This is because PPO never improved on the warm start.

## 4. Conclusion

- **The fixes did make the RL "perform better":** completion and delay went from far worse than FCFS to equal to it.
- **They did not produce a fairness gain.** Under the frozen PPO budget and settings, RL training did not improve on a good starting policy, and mostly degraded it. So on this corridor, neither the R8 reward nor the R7 urgency term beats FCFS on starvation.
- **This agrees with G0's finding:** about 94% of waiting is physical contention or deadlock avoidance, which reordering feasible trains cannot remove.
- **What could still change it** (not run; each would be a new, pre-registered step):
  - a smaller PPO step size or a KL penalty towards the warm-start policy, so fine-tuning cannot drift away (this breaks the "same settings as delay-only PPO" rule unless both are rerun);
  - adding "time since ready" to the observation, so the imitation can match FCFS exactly;
  - a non-work-conserving heuristic that holds trains to keep a path open for a starving train.

## 5. Post-hoc: "better in any sense" (owner request, not pre-registered)

After G1 and P5b, the project owner asked for any improvement, by any margin, to count. **This is a post-hoc criterion.** It is reported next to the pre-registered verdicts and does not replace them: the Stage 1 target was fixed before any test run, and changing it afterwards could not be told apart from searching for a result.

**Method** (`experiments/p5_posthoc_any.py`, `results/p5/posthoc_any_improvement.csv`):
- **Comparisons:** 6 fairness configurations × 4 references (FCFS `entry_time`, MDF, delay-only PPO, delay-only PPO v2) × 14 metrics = 336 paired comparisons on the 40 test scenarios.
- **Metrics:**
  - starvation at 10, 20 and 30 min;
  - total delay;
  - mean, p95 and max `d_i`;
  - Gini;
  - worst decile;
  - max `W`;
  - share with `W > 20 min`;
  - max consecutive denials;
  - |direction gap|;
  - completion.
- **What counts:** an improvement counts if the difference favours the fairness configuration and its Wilcoxon p, Holm-adjusted over all 336 comparisons, is below 0.05.

**Metrics better (worse) after Holm**, out of 14:

| Fairness configuration | vs FCFS | vs MDF | vs delay-only PPO | vs delay-only PPO v2 |
|---|---|---|---|---|
| R7 heuristic (τ 10) | 0 (0) | 3 (1) | **11** (0) | **5** (0) |
| R7 heuristic (τ 20/30) | 0 (0) | 3 (2) | **11** (0) | **3** (1) |
| R8 RL v2 (τ 20) | 0 (3) | 0 (0) | **11** (0) | 0 (0) |
| R8 RL P5 (τ 10 / 20 / 30) | 0 (8 / 12 / 8) | 0 (8 / 12 / 8) | 1 / 0 / 1 | 0 (7 / 11 / 7) |

**Under this criterion:**
- **Against delay-only PPO**, the comparator the target names, both the R7 heuristic and the RL v2 are better on 11 of 14 metrics and worse on none. This includes starvation at every τ:
  - heuristic −16% at 20 min, −30% at 30 min;
  - RL v2 −10% at 20 min, −20% at 30 min.
- **The R7 heuristic is also better than the like-for-like delay-only PPO v2:**
  - starvation at 20 min −5 to −6%, at 30 min −13 to −16%;
  - max consecutive denials −39 to −42%;
  - the τ 10 setting also on mean `d_i` and the worst decile.
- **Against MDF**, the heuristic is better on starvation at 20 min (−7 to −8%), at 30 min (−14 to −17%) and on consecutive denials (−29 to −32%). It is worse on max `W` (+13 to +14%) and, for the τ 20/30 setting, on total delay (+2.7%).
- **Against FCFS, no improvement survives the correction.** Without correction:
  - the heuristic shows −1.1% starvation at 10 min and −10% max consecutive denials;
  - the RL v2 shows −7.8% max `W` (Holm p = 0.051).

  The RL v2 is significantly worse than FCFS on starvation at 20 and 30 min and on consecutive denials.
- **The P5 RL is not better than any reference on any metric**, except one or two against delay-only PPO.

**Reading.** "Slightly better in some sense" holds against delay-only PPO, against MDF and, for the heuristic, against PPO v2. It does not hold against FCFS, the simplest dispatcher, on any metric after correction.
