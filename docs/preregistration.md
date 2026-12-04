# Pre-registration: bias analysis and gate G0 (P4: R6, E2)

*Simulation, synthetic. Written 2026-12-04, before any bias analysis. The git commit that adds this file is the evidence of its date: it precedes every file under `results/p4/` that contains an effect estimate. The analysis code (`src/fairness/bias.py`, `experiments/p4_bias_analysis.py`, `experiments/p4_sensitivity_runs.py`) is in the same commit. Settles decisions **D8** (final) and **D9**.*

Changes after this commit go in the dated Deviations list of `project_plan.md`, with the reason. The analysis is run exactly as written here.

## 0. What had been seen when this was written

- **P2:** run status, unfinished trains, counters and checker results of the greedy test driver on all 100 scenarios. No delay or fairness numbers.
- **P3:** for every baseline, only completion, deadlocks, checker results and runtime. Two **validation** selection metrics were used to pick models:
  - PPO: mean total delay per validation run, by checkpoint;
  - Khadilkar: completed runs and mean notebook J, by (α, τ).
- On the 10 perturbed Konkan timetables (D3): the notebook replication J.

No `d_i`, waiting, denial or starvation value of any baseline, and no group comparison (by direction, trip length or entry time), had been computed on any scenario. Per-train metrics for the baselines were stored by P3, but not read.

## 1. Policies and data

| Baseline | Runs per scenario | Notes |
|---|---|---|
| `fcfs_train_id`, `fcfs_entry_time`, `fcfs_random` | 1 each | D7 tie-breaks. Analysed as three separate baselines. |
| `mdf` | 1 | |
| `khadilkar_rl` | 3 (seeds 0, 1, 2) | Q-tables trained on the train split, (α, τ) chosen on validation. |
| `ppo` | 3 (seeds 0, 1, 2) | Delay-only MaskablePPO, best validation checkpoint. |

- All runs use the study configuration (`STUDY_SIM_CONFIG`) and D2 rule (a). They are paired: the same scenarios, with each scenario's seed used for every policy.
- **Primary analysis split: test (40 scenarios).** It is held out by location and seed, and no baseline was trained or selected on it.
- **Robustness split: validation (20 scenarios).** It is reported in the same way, but it was used for model selection.
- The **train split is not analysed**, because the RL baselines were fitted on it.
- **Trains:** all 81 moving trains, censored ones included. The four D1 trains are excluded and listed, as everywhere.

## 2. Outcome

The outcome is the normalized delay `d_i = D_i / n_i` in seconds per section, using definitions **v1.1** (`docs/definitions.md`).

**D8 (final): unfinished trains.** A censored train keeps the delay accrued by the end of the run, **plus 7,200 s (2 h)**. The sensitivity analysis uses 0 h and 4 h. The penalty is added to `D_i` before dividing by `n_i` (the full route length).

## 3. Primary analysis: systematic effects on `d_i` (R6)

**Model (D9).** This is a two-stage, scenario-level analysis, the equal-weight summary-statistics form of a random-effects model for scenario.
1. Within each scenario, fit by ordinary least squares over its 81 trains:

   `d_i = b0 + b_dir · up_i + b_len · (n_i / 49) + b_entry · (r_i − min r) / IQR(r) + e_i`

   - `up_i` is 1 for up trains (increasing station number) and 0 for down trains.
   - `n_i` is sections traversed. 49 is the IQR of `n_i` in the base timetable (9 to 58 sections).
   - `r_i` is the train's release time in that scenario (entry hour as a continuous time). The IQR is taken within the scenario.

   So all three effects are in **s/section**, each adjusted for the other two:
   - **direction:** up minus down;
   - **length:** going from a 9-section to a 58-section trip;
   - **entry:** going later by one interquartile range of release times.
2. For a seeded policy, average the three seed coefficients within each scenario.
3. The effect estimate is the mean over scenarios.

Trains within a scenario are never treated as independent. A permutation test is not used.

*Why release time, not clock hour.* Plan §2 called the entry variable a "clock hour". The timetable spans about 50 h, so a clock hour mixes the first and second days. Compression and initial delays also move releases within a scenario. Release time keeps the order in which trains meet the line. Clock hour in four 6-hour blocks is reported as a secondary, descriptive analysis (§7).

**Confidence intervals.**
- Percentile intervals from a **scenario-level bootstrap**: resample the 40 scenarios with replacement, **B = 20,000**, seed 20261204, the same resamples for every statistic.
- **Multiple comparisons:** the G0 family has 6 baselines × (3 effects + 1 tail criterion) = **24** intervals. G0 uses Bonferroni-simultaneous intervals at level 1 − 0.05/24 (99.79%). Unadjusted 95% intervals are reported next to them.

**Practical-significance size (D9): δ = 30 s/section.** This is a data attribute fixed before any result: the median trip is 27 sections and 9.0 h free-flow. So δ is about 13.5 min over a median trip, the order of a punctuality threshold, and about 3% of the median free-flow time per section (937 s).

**Effect criterion.** A direction, length or entry effect of a baseline **meets the criterion** if:
- its adjusted interval excludes 0, **and**
- |estimate| ≥ δ.

Whether the whole adjusted interval lies beyond ±δ (the strong form) is reported too, but it is not required.

## 4. Tail delay attributable to starvation

**τ (D9) = 20 min (1,200 s), the default.** This is the middle of the E3 grid {10, 20, 30} min.

**4.1 Starvation and its attribution.**
- A **starvation spell** is a waiting spell longer than τ (definitions §2).
- It is **policy-attributable** if it contains **at least one denial** (D6): during the spell the train was ready and guard-feasible, and the policy moved others or held it.
- A starvation spell with no denial is attributed to contention or deadlock avoidance (physical or reservation waiting), not to the policy.

**4.2 Statistics per scenario** (with the D8 penalty):
- **A:** the share of the worst decile's delay spent in policy-attributable starvation spells: `Σ_{i∈tail} W_sd_i / Σ_{i∈tail} D_i`. The worst decile is the ⌈81/10⌉ = 9 trains with the largest `d_i`, and `W_sd_i` is the waiting inside the train's policy-attributable starvation spells.
- **G:** worst-decile mean `d_i` minus median `d_i` (s/section).

Both are averaged over scenarios, and over seeds first for the RL baselines. The intervals are as in §3, from the same family of 24.

**Tail criterion.** A baseline **meets the criterion** if all three hold:
- A ≥ 0.25 (at least a quarter of the tail's delay is policy-attributable starvation);
- the adjusted lower bound of A is ≥ 0.10;
- G ≥ δ (the tail is materially worse than the typical train).

**4.3 Attribution evidence** (reported, not part of the rule). For each baseline, all trains and starved trains are reported separately with:
- their waiting split into policy, physical and reservation waiting;
- the share of their waiting that falls in denied starvation spells;
- their mean number of denials.

## 5. Gate G0

**Eligibility.** A baseline can trigger a G0 pass only if its **train completion rate on the test split is at least 95%**, pooled over runs and seeds. Below that, its delays are dominated by censoring and the D8 penalty, so they show a failure to complete, not dispatch bias. Such a baseline is still analysed and reported, and its failure is stated.

**G0 passes** if at least one eligible baseline meets the effect criterion for direction, length or entry (§3), **or** meets the tail criterion (§4). Otherwise **G0 fails.**

The decision is made on the primary analysis only. The sensitivity analyses (§6) are reported next to it.
- If any of them reverses the verdict, the verdict is reported as **fragile**, naming the analysis that reversed it.
- A reversal by the reservation-off diagnostic does not count, because it is not a study configuration.

## 6. Sensitivity analyses (all reported, none changes the rule)

| Analysis | What changes | Policies |
|---|---|---|
| D8 penalty | 0 h and 4 h instead of 2 h | all |
| τ | 10 min and 30 min (tail criterion) | all |
| Validation split | 20 validation scenarios instead of test | all |
| D2 rule (b) | Run time `min(TTRunTime, MinRunTime)` (`docs/data_validation.md`). Rerun on the test scenarios. | heuristics only |
| Reservation off | No slot reservation and no gridlock check. Rerun on the test scenarios. **Diagnostic only.** Deadlocks are expected and reported. | heuristics only |

The RL baselines are not rerun under rule (b) or with reservation off. Both were trained with rule (a) and the study guard, so a rerun would test transfer, not bias. Each sensitivity analysis computes its own Bonferroni family over the baselines it contains.

## 7. Secondary analyses (descriptive, not part of G0)

- **FCFS tie-break comparison (R6).** For each pair of FCFS variants, the paired per-scenario difference in:
  - mean `d_i`, p95 `d_i`, Gini of `d_i`, direction gap;
  - the share of starved trains (τ = 20 min);
  - a **train-ID effect**, which is the coefficient of the train-ID rank (0 to 1) added to the §3 model. It shows whether the ID order itself advantages trains.

  Intervals are 95% and Bonferroni over 3 pairs × 6 measures.
- **Worst tie-break for P5.** The R7 base policy is the FCFS variant with the **highest mean share of starved trains** (τ = 20 min) on the test split. Ties are broken by the higher Gini, then by name. This is fixed here so the choice is not made after P5 starts.
- **Run-level metrics** (requirements §6) per baseline: means over scenarios with 95% intervals.
- **Entry clock hour:** the mean `d_i` per 6-hour block of the base-timetable origin hour, relative to the scenario mean.

## 8. Stage 1 target (E3), restated for P5

On the test split, with τ in {10, 20, 30} min as swept, a fairness-aware policy meets the target against **delay-only PPO** (mean over its 3 seeds) if all of these hold:
- its **starvation rate** (share of trains with a spell longer than τ, averaged over scenarios) is **at least 20% lower**;
- its **total delay** (sum of `D_i` with the 2 h D8 penalty, averaged over scenarios) is **at most 10% higher**;
- its **completion rate is no lower**;
- it has **no more deadlocked runs**.

Paired scenario-level bootstrap and Wilcoxon signed-rank tests, as in the plan for P5. The target may be revised only before any P5 test evaluation, with a Deviations entry.

## 9. If G0 fails: pivot

If G0 fails, report the null result and deliver an **infrastructure bottleneck analysis** instead of Stage 1:
- where waiting accumulates, by station and section and by class (physical, reservation, disruption);
- which locations dominate the worst-decile trains;
- a capacity what-if: one extra track at each of the three worst stations, rerun with the heuristics on the test scenarios.

## 10. Implementation

| Part | Code |
|---|---|
| Constants and statistics | `src/fairness/bias.py` (`TAU_S`, `DELTA_S`, `PENALTY_S`, `B`, `TAIL_SHARE_*`, `MIN_COMPLETION`); tested in `tests/test_bias.py` |
| Spell attribution | `train_metrics(..., spells_out=)`, which exposes the spells already behind `max_spell_s`. No definition changes. |
| Sensitivity reruns | `experiments/p4_sensitivity_runs.py` |
| Analysis and G0 | `experiments/p4_bias_analysis.py` → `results/p4/` (`effects.csv`, `fcfs_tiebreak.csv`, `secondary_metrics.csv`, `waiting_attribution.csv`, `entry_clock_blocks.csv`, `g0_decision.json`, `effects_forest.png`) |
| Test access | logged in `results/p4/test_access_log.csv` (and `results/p3/test_access_log.csv` for the baseline runs) |
