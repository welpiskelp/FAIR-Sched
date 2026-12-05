# G1 report: fairness mechanisms (P5: R7, R8, E3, E4), RQ2 verdict

*Addendum: `docs/g1b_report.md` (P5b, fairness-aware RL v2; verdict unchanged here).*

*Simulation, synthetic. Konkan-derived scenarios with synthetic disruptions. 2026-12-05. Protocol: `docs/p5_protocol.md` (commit `472f100`, before any validation selection or test run). Results: `results/p5/`.*

**Verdict (protocol §7 rule): RQ2 is partly supported.** The only configuration that meets the Stage 1 target is the R7 heuristic at τ = 30 min, and only against delay-only PPO. Against FCFS it changes nothing: starvation +1.0% (n.s.) and total delay +0.5%. Its advantage over PPO is therefore FCFS's advantage, not the urgency term's. **In substance the waiting-history term does not reduce starvation at bounded cost on this corridor.**
- The heuristic is indistinguishable from its base policy.
- The fairness-aware RL starves *more* trains than FCFS and MDF, at 1.4–3.8× their total delay.

The rule's "partly supported" is reported as written. The protocol made it a weak verdict because PPO is a weak comparator, and this result shows why.

## 1. What was run

| Item | Value |
|---|---|
| Code | `472f100` (protocol, heuristic, reward, selection) plus the P5 runner and analysis scripts committed with this report |
| Simulator | `STUDY_SIM_CONFIG` (reservation + gridlock check), D2 rule (a), definitions v1.1 |
| Scenarios | Sweep and selection: 20 validation. Final: 40 test, each run once (`results/p5/test_access_log.csv`, with the SHA-256 of the protocol and of `selected.json`). Train split: RL training and the R8 normalization only. |
| R7 sweep | `w_wait, w_den, w_move ∈ {0,1,4}` × τ ∈ {10, 20, 30} min. 79 settings × 20 scenarios = 1,580 runs, 0 checker failures, 0 deadlocks. |
| R8 sweep | λ ∈ {0.25, 1, 4} × τ ∈ {10, 20, 30} min, seed 0. Frozen P3 network, budget and hyperparameters (config diff test). Best checkpoint by validation J. |
| R8 normalization | FCFS (`entry_time`) on the train split: d_ref = 215.1 s/section; s_ref = 10.38 / 1.237 / 0.282 (τ = 10 / 20 / 30 min) |
| Statistics | Scenario-level paired differences; bootstrap 95% CIs (B = 20,000, seed 20261204); two-sided Wilcoxon signed-rank; Holm within each family |
| Baselines | P3 test runs (P4 cache), not rerun |

**Chosen on validation** (`results/p5/selected.json`):

| τ | R7 heuristic (`w_wait:w_den:w_move`) | Starvation vs base (val) | R8 RL | Eligible λ |
|---|---|---|---|---|
| 10 min | 0 : 1 : 1 | 0.761 → 0.754 | λ = 0.25 | 2 of 3 |
| 20 min | 0 : 1 : 0 | 0.496 → 0.493 | λ = 0.25 | 1 of 3 |
| 30 min | 0 : 1 : 0 | 0.312 → 0.310 | λ = 0.25 | 2 of 3 |

- **Heuristic:** all 27 settings were eligible at every τ, because the delay changes are tiny. The best settings lowered validation starvation by 0.1–0.7 points. The chosen weight is always the consecutive-denials term.
- **RL:** λ = 1 and 4 mostly collapsed, leaving many runs unfinished.
- **The RL choice at τ = 20 starved more trains than delay-only PPO on validation** (0.667 vs 0.589). λ = 0.25 was the only λ within its delay bound.

**Seeds.** For compute reasons (Deviations, 2026-12-05), the τ = 10 and 30 min RL configurations were evaluated with training seed 0 only. τ = 20 min and both RL ablations use seeds 0, 1 and 2. This was recorded in `selected.json` before the test run.

## 2. Results on test (40 scenarios)

Levels are means over scenarios, with RL seeds averaged within each scenario. Total delay includes the 2 h D8 penalty. Full table with CIs: `results/p5/test_summary.csv`. Figure: `results/p5/pareto_test.png`.

| Policy | Total delay (h) | Starved, 10 min | Starved, 20 min | Starved, 30 min | Completion | Horizon runs |
|---|---|---|---|---|---|---|
| FCFS `entry_time` (base) | 127.9 | 0.763 | 0.513 | 0.325 | 1.000 | 0/40 |
| MDF | 125.1 | 0.758 | 0.553 | 0.383 | 1.000 | 0/40 |
| Khadilkar RL | 127.9 | 0.765 | 0.507 | 0.349 | 1.000 | 0/120 |
| Delay-only PPO | 458.3 | 0.789 | 0.606 | 0.470 | 0.957 | 7/120 |
| **R7, τ = 10** (0:1:1) | 126.2 | **0.754** | 0.509 | 0.316 | 1.000 | 0/40 |
| **R7, τ = 20 and 30** (0:1:0) | 128.5 | 0.762 | **0.515** | **0.328** | 1.000 | 0/40 |
| **R8, τ = 10** (seed 0) | 483.3 | **0.758** | 0.634 | 0.546 | 0.958 | 3/40 |
| **R8, τ = 20** (3 seeds) | 413.6 | 0.775 | **0.637** | 0.522 | 0.966 | 37/120 |
| **R8, τ = 30** (seed 0) | 179.8 | 0.784 | 0.602 | **0.443** | 1.000 | 0/40 |

Bold marks each configuration at its own τ. The R7 settings chosen at 20 and 30 min are the same (0:1:0), so they share one set of runs.

**Against the Stage 1 target** (`results/p5/targets.csv`). The starvation reduction is at each configuration's own τ. Delay ratio = total delay / reference.

| Config | vs delay-only PPO | vs FCFS `entry_time` | vs MDF |
|---|---|---|---|
| R7, τ = 10 | −4.4% starvation (Holm p < 0.001), delay 0.28× — **target not met** (< 20%) | −1.1% (p = 0.16), 0.99× | −0.5% (p = 1), 1.01× |
| R7, τ = 20 | −15.1% (p < 0.001), 0.28× — **not met** | +0.4% (p = 1), 1.005× | −6.9% (p = 0.002), 1.03× |
| R7, τ = 30 | **−30.1%** (p < 0.001), 0.28× — **meets the target** | +1.0% (p = 1), 1.005× | −14.2% (p < 0.001), 1.03× |
| R8, τ = 10 | −3.9% (p = 0.001), 1.06× — not met | −0.6% (p = 1), 3.78× | 0.0%, 3.86× |
| R8, τ = 20 | **+5.1%** (p = 0.08), 0.90× — not met | **+24.2%** (p < 0.001), 3.24× | +15.1% (p < 0.001), 3.31× |
| R8, τ = 30 | −5.8% (p = 0.21), 0.39× — not met | **+36.3%** (p < 0.001), 1.41× | +15.7% (p = 0.001), 1.44× |

The CIs of each difference and ratio are in `results/p5/comparisons.csv`.

**How to read it:**
- **The heuristic is FCFS.** Against its base policy, starvation changes by −1.1% to +1.0% (all n.s.) and total delay by −1.3% to +0.5%.
  - The τ = 20/30 setting is significantly slower, but only by +0.5% (Holm p = 0.037).
  - It beats MDF on starvation at 20 and 30 min, because MDF starves more than FCFS (G0 report).
  - It beats PPO because PPO is far worse than FCFS on everything.
  - It cannot do more: it only reorders trains that are already guard-feasible, and 94% of waiting is physical contention or deadlock avoidance (G0 report §2). A starving train is usually not feasible, so no ranking can move it.
- **The fairness-aware RL is worse than the heuristics, and unstable.**
  - At τ = 20 it starves more than delay-only PPO (+5%, n.s.) and much more than FCFS (+24%), at 3.2× FCFS's total delay.
  - One of its three seeds (seed 1) left 37/40 test runs at the horizon. Its validation-selected checkpoint had finished only 4/20 validation runs, but it still had the lowest J of its run.
  - Only the τ = 30 model is reasonably stable: 1.4× FCFS's delay, all runs complete. It still starves more than FCFS.
- **Checker and safety.** 0 violations in all P5 test runs and 0 deadlocks. 57 RL test runs (of 480) stopped at the horizon, with their unfinished trains counted and the D8 penalty applied.
- **Decision time:** R7 0.05–0.06 ms per decision (the same as FCFS); R8 1.1–1.2 ms.

## 3. E4 ablations (τ = 20 min, test; `results/p5/ablations.csv`, Holm within the family)

| Comparison (A vs B) | Starvation (20 min), A − B | Total delay, A / B | Reading |
|---|---|---|---|
| RL without waiting features vs full RL | +1.6 pts [0.4, 2.8], Holm p = 0.044 | 0.79 [n.s.] | The fairness observations lower starvation slightly, within an RL that is worse than FCFS. |
| RL without starvation penalty (λ = 0) vs full RL | +0.9 pts [−0.5, 2.2], p = 0.44 | 0.78, Holm p = 0.037 | The penalty term makes no detectable difference to starvation and costs total delay. |
| Base policy (all weights 0) vs R7 (0:1:0) | −0.2 pts [−0.7, 0.3], p = 1 | 0.995, p = 0.033 | The denial weight does nothing measurable. |
| R7 vs R8 (τ = 20) | −12.2 pts [−13.9, −10.5], p < 0.001 | 0.31, p < 0.001 | The heuristic beats RL on both. |

The other heuristic weights had no ablation to run: the τ = 20 setting has only one non-zero weight. Their validation effects are in the sweep (`results/p5/val_summary.csv`, `pareto_val.png`). No setting lowers validation starvation by more than 0.7 points against the base. Some raise it by up to 6.9 points, namely those with a non-zero `w_wait` (prioritising total waiting resembles MDF, which also starves more). Total delay stays within −0.5% to +1.4% of the base.

The optional ablation (delay-only PPO with fairness features) was not run, for compute reasons (protocol §4).

## 4. Deviations, limits and what was not done

- **Deviations** (also in `project_plan.md` §9):
  - the "supported" level of the verdict also requires beating FCFS, set in the protocol before any test run;
  - R8's `W_i − τ` is read per waiting spell;
  - the sweep used one RL seed;
  - τ = 10/30 RL were tested with one seed;
  - the heuristic sweep was run under a second Python (numpy 2.4.1). Three runs re-checked under the project venv are identical;
  - the RL runs were executed by the user in a separate terminal, after Claude Code stopped the first attempt on low memory;
  - the Pareto figures were redrawn after the analysis (presentation only).
- **The RL result is limited by training instability, not only by the reward.**
  - Within the frozen 1M-step budget, every P5 config's training was unstable, as in P3: validation quality swings by orders of magnitude between checkpoints.
  - A larger budget, reward clipping or other PPO settings might do better. They were not tried, because the budget is frozen to match delay-only PPO (plan §7).
- **The heuristic is work-conserving and only reorders feasible trains** (R7 as specified). A non-work-conserving rule, which holds other trains to keep a path open for a starving train, was not in scope. Given the waiting attribution, it is the obvious candidate if RQ2 is pursued.
- **The 20% target against delay-only PPO was not the informative comparison.** Most of the "starvation" counted at τ = 20 min (about half of all trains, even under FCFS) is physical waiting on single-track sections.

## 5. Verdict and recommendation

**RQ2: partly supported, by the pre-registered rule; not supported in substance.**
- The R7 heuristic at τ = 30 min reduces starvation by 30% against delay-only PPO at 0.28× its total delay. It does so only because it behaves like FCFS: against FCFS, the waiting-history term changes neither starvation nor delay measurably.
- The fairness-aware RL does not reach FCFS on starvation or delay at any τ.

**Recommendation for P6 (Stage 2, observation faults).**
- Take **FCFS and the R7 heuristic (τ = 20, 0:1:0)** as the policies under faults, instead of the fairness-aware RL. They are stable and complete every run, so fault effects will not be confounded by training collapse.
- Keep delay-only PPO only as the "naive RL" the plan requires, and report its instability.
- Alternatively, before P6, spend a bounded extra effort (one round) on a non-work-conserving R7 variant. This would be a new P5b with its own validation selection and its own single test run, recorded as a deviation.

**Request:** approve the G1 verdict and choose one of:
- (a) proceed to P6 as recommended;
- (b) a bounded P5b on a non-work-conserving heuristic first;
- (c) stop after Stage 1 (core definition of done met: R1–R8, E1–E4, G0, RQ2 verdict).
