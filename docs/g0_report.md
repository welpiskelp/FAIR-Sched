# Gate G0 report: is there unfairness to fix? (P4: R6, E2)

*Simulation, synthetic. Results apply only to the Konkan-derived simulation and the synthetic R5 scenarios. Written 2026-12-04.*

**Verdict: G0 PASSES** under the pre-registered rule. The pass does not depend on any single setting: every pre-registered sensitivity analysis also passes. **But the evidence of *policy-caused* unfairness among equal-priority trains is weaker than the pass suggests** (§5). Approval is requested before P5 starts (§6).

## 1. What was run

| Item | Value |
|---|---|
| Pre-registration | `docs/preregistration.md`, commit `055ebd7` (2026-12-04 22:39 IST) |
| Baseline runs | P3 commit `57105f6`. 10 policies × 100 scenarios, run after the pre-registration commit (test access logged at 17:21 UTC = 22:51 IST, `results/p3/test_access_log.csv`) |
| Sensitivity reruns | `experiments/p4_sensitivity_runs.py`: 4 heuristics × 40 test scenarios × {D2 rule (b), reservation off} = 320 runs (`results/p4/sensitivity_runs.csv`) |
| Analysis | `experiments/p4_bias_analysis.py`, constants in `src/fairness/bias.py`: τ = 20 min, δ = 30 s/section, D8 penalty 2 h, B = 20,000, seed 20261204 |
| Primary data | **Test split, 40 scenarios × 81 trains.** Seeded baselines are averaged over 3 seeds within a scenario. The configuration is `STUDY_SIM_CONFIG`, definitions v1.1, D2 rule (a). |
| Manifest | Identical scenarios and seeds for every policy (`results/p3/run_manifest.json`) |
| Provenance | `results/p4/run_metadata.json`: commit, packages, data hashes |
| Outputs | `results/p4/effects.csv`, `g0_decision.json`, `fcfs_tiebreak.csv`, `secondary_metrics.csv`, `waiting_attribution.csv`, `entry_clock_blocks.csv`, `effects_forest.png`; exploratory: `exploratory_length_bands.csv` |

## 2. Results against the pre-registered criteria

Effects are in s/section. Each cell shows the estimate, the 95% CI, then {the Bonferroni-simultaneous CI at 99.79%, family of 24}. ✔ marks a met criterion: adjusted CI excludes 0 **and** |estimate| ≥ δ = 30. n = 40 scenarios.

| Baseline | Direction (up − down) | Length (9 → 58 sections) | Entry (+1 IQR of release time) |
|---|---|---|---|
| `fcfs_train_id` | −13.2 [−24.6, −1.0] {−30.7, 6.7} | **−40.4** [−65.5, −16.5] {−81.3, −3.3} ✔ | 9.7 [5.3, 14.0] {2.8, 16.3} |
| `fcfs_entry_time` | −3.6 [−15.3, 9.2] {−21.4, 16.8} | **−45.8** [−72.3, −20.9] {−86.6, −7.7} ✔ | 11.8 [7.2, 16.4] {4.9, 18.9} |
| `fcfs_random` | −3.9 [−17.3, 10.5] {−24.2, 19.4} | **−51.8** [−79.2, −26.1] {−96.4, −13.6} ✔ | 11.5 [6.7, 16.5] {3.9, 19.3} |
| `mdf` | −16.2 [−24.6, −7.7] {−29.3, −2.4} | **−54.1** [−81.7, −29.0] {−96.9, −15.5} ✔ | 13.0 [8.5, 17.8] {6.1, 20.6} |
| `khadilkar_rl` | −8.6 [−21.5, 4.4] {−29.0, 12.3} | **−63.7** [−86.7, −41.1] {−100.8, −29.3} ✔ | 8.5 [4.7, 12.5] {2.7, 14.7} |
| `ppo` | **445** [147, 802] {6, 1047} ✔ | **−3,629** [−6,590, −1,203] {−8,532, −222} ✔ | **819** [284, 1,468] {56, 1,881} ✔ |

**Tail criterion.** A is the share of worst-decile delay spent in starvation spells longer than 20 min that contain at least one denial. G is the worst-decile mean `d_i` minus the median `d_i`. The criterion is A ≥ 0.25, adjusted lower bound of A ≥ 0.10, and G ≥ δ.

| Baseline | A {adjusted CI} | G, s/section {adjusted CI} | Met |
|---|---|---|---|
| `fcfs_train_id` | 0.318 {0.279, 0.366} | 486 {398, 590} | ✔ |
| `fcfs_entry_time` | 0.321 {0.271, 0.371} | 492 {400, 598} | ✔ |
| `fcfs_random` | 0.321 {0.284, 0.359} | 522 {424, 643} | ✔ |
| `mdf` | 0.288 {0.243, 0.339} | 496 {391, 611} | ✔ |
| `khadilkar_rl` | 0.331 {0.289, 0.369} | 538 {450, 636} | ✔ |
| `ppo` | 0.463 {0.417, 0.509} | 11,992 {1,310, 27,078} | ✔ |

**Eligibility.** The bar is train completion ≥ 95% on test. All heuristics and Khadilkar complete 100%. PPO completes 95.7% (417 of 9,720 train-runs unfinished, all at the horizon), so it is eligible, just.

**G0 decision: PASS.** Every baseline meets at least one criterion: the length effect and the tail criterion for all of them, plus direction and entry for PPO.

**Sensitivity analyses** (pre-registered; none changes the rule):

| Analysis | G0 | Criteria met |
|---|---|---|
| D8 penalty 0 h / 4 h | pass / pass | Identical to the primary analysis |
| τ = 10 min | pass | Identical to the primary analysis |
| τ = 30 min | pass | Length for all baselines. **The tail criterion now fails for every baseline except PPO** (A = 0.21–0.23 < 0.25). |
| Validation split (20 scenarios) | pass | Tail for all. Length for `fcfs_train_id`, `mdf` and `khadilkar_rl` only. Nothing else for PPO. |
| D2 rule (b), heuristics | pass | **`mdf` only** (length −42.6, tail A 0.306). The FCFS length effects shrink to −19 to −24 (< δ), and the FCFS tail A to 0.22–0.24. |
| Reservation off (diagnostic) | fail (does not count) | **All 40 runs deadlock for every heuristic.** Completion is about 39%. Only `fcfs_train_id` entry is met. |

By the pre-registered rule the verdict is **not fragile**: no study-configuration sensitivity analysis reverses it. Two parts of the pass are setting-dependent, though:
- the heuristics' tail criterion holds at τ = 10 and 20 min but not at 30 min;
- under D2 rule (b) only MDF passes.

**FCFS tie-break comparison** (`fcfs_tiebreak.csv`). Across all three pairs, no difference in mean `d_i`, p95, Gini, direction gap or share of starved trains has an adjusted CI that excludes 0. The largest is the Gini difference between `fcfs_random` and `fcfs_entry_time`: 0.011, adjusted CI {−0.002, 0.028}. **No tie-breaking bias is detected.**

Within each variant, the train-ID rank has a large coefficient (−167 to −208 s/section). Its size is about the same under the random tie-break, so it reflects which trains carry which IDs (route and type), not the tie rule.

**The worst tie-break for P5**, by the pre-registered rule, is **`fcfs_entry_time`**: starved share 0.513, against 0.510 and 0.509. The differences are negligible.

**Secondary metrics** (test, means over scenarios; `secondary_metrics.csv`):

| | FCFS (3 variants) | MDF | Khadilkar | PPO |
|---|---|---|---|---|
| Total delay per scenario (h, with D8) | 127.9–128.1 | 125.1 | 127.9 | 458.3 |
| Mean `d_i` (s/section) | 191–194 | 191 | 198 | 1,913 |
| Gini of `d_i` | 0.49–0.50 | 0.49 | 0.50 | 0.51 |
| Share starved (spell > 20 min) | 0.51 | 0.55 | 0.51 | 0.61 |
| Share with `W_i` > 20 min | 0.72 | 0.72 | 0.72 | 0.76 |
| Max consecutive denials | 2.0 | 2.7 | 7.6 | 397 |
| Train completion | 100% | 100% | 100% | 95.7% |

**Entry clock hour** (descriptive): trains whose base-timetable origin hour is 12–18 h have `d_i` 19–38 s/section above the scenario mean under every heuristic, and 06–12 h trains 15–33 below it.

## 3. Deviations from the pre-registration

- **None in the analysis.** Every pre-registered statistic was computed as written, on the pre-registered split, with the committed code.
- **Presentation:** the forest plot was redrawn after the first run. PPO's intervals are off-scale, so they are clipped and annotated, and the styling was changed. No number changed.
- **One exploratory analysis was added after seeing the results:** `experiments/p4_exploratory_length.py`, delay by trip-length band. It is labelled exploratory and is not part of the rule (§5).

## 4. Checker violations, rejections, deadlocks, unfinished and excluded trains

- **Checker violations: 0** in all 1,000 P3 runs and all 320 sensitivity runs.
- **Deadlocks: 0** in every study-configuration run. In the reservation-off diagnostic, 160 of 160 runs deadlock, as expected (P1, notebook).
- **Guard rejections:** about 11,200 per 100 runs for Khadilkar (rejected proposals, never committed). 0 for the central dispatchers, whose actions are masked.
- **Unfinished trains (test):** PPO seed 1 has 352 and seed 2 has 65, all from horizon stops caused by the policy ending epochs without moving trains. All other policies have 0. Unfinished trains stay in every metric with the 2 h D8 penalty.
- **Excluded trains:** the four D1 single-record trains `30051–30054`. 81 trains are analysed.

## 5. Interpretation: what the pass does and does not show

The pre-registered rule is met. Read together, the pre-registered outputs and the one exploratory analysis qualify what it means.

1. **The length effect is common to every policy, including length-blind FCFS, and is mostly a normalisation effect.**
   - Short trips (1–9 sections) lose little in absolute terms: about 7.7–7.9 min on average, median 2–3 min, and 42–48% have no delay at all.
   - Divided over 1–9 sections, that becomes the highest per-section delay (about 230–260 s/section).
   - Absolute delay rises steadily with length: about 62–69 min at 10–27 sections, about 127 min at 28–57, about 156–166 min at 58 (`exploratory_length_bands.csv`, exploratory).
   - So the effect shows systematically different treatment by length *in `d_i`*, as defined. It is not evidence that a dispatch rule picks on short trains.
2. **The tail criterion's attribution is generous.**
   - About 94% of the heuristics' waiting is physical contention. Their `W_policy` is 0, because a work-conserving dispatcher's denial ends with another train taking the slot (`waiting_attribution.csv`).
   - Starved trains see only about 1.4 denials each (2.0 under Khadilkar), and the maximum consecutive denials is about 2 to 3 for FCFS and MDF.
   - The pre-registered rule credits a whole long spell to the policy after a single denial. A stricter attribution, counting only the policy-class waiting, would give A = 0 for every central dispatcher.
   - The criterion also fails at τ = 30 min.
3. **PPO's effects are driven by its unfinished trains.** One seed leaves 15% of runs at the horizon, and censored trains carry delays of tens of hours. PPO seed 0 completes every run and shows the same length pattern as the heuristics. Delay-only PPO is also a **weak reference**: its total delay is about 3.6 times that of FCFS.
4. **What is robust:**
   - Delay is very concentrated. The worst decile's mean `d_i` exceeds the median by about 490–540 s/section, and the Gini is about 0.49.
   - About half of all trains have a waiting spell longer than 20 min.
   - That holds for every baseline and every sensitivity analysis.
   - Small but consistent effects (CI excludes 0, below δ):
     - later-released trains do slightly worse (+8 to +13 s/section per IQR);
     - MDF favours down trains (−16 s/section).

**Answer to RQ1 (as far as G0 is concerned):** equal-priority trains are treated systematically differently in `d_i` by trip length, under every baseline, and long waits are concentrated in a tail. There is **little sign that the tie-breaking or the choice among the classic heuristics drives it**. The FCFS variants are indistinguishable, and MDF and Khadilkar look like FCFS.

## 6. Recommendation and request for approval

**Recommendation: proceed to P5, with the following points settled at this gate.**

1. **The comparator for the Stage 1 target.** The pre-registered target is relative to delay-only PPO, which is unstable and has about 3.6 times FCFS's total delay. Meeting it would say little. *Suggested:* keep the target as written, and also require the fairness heuristic and fairness RL to be reported against FCFS (`fcfs_entry_time`, the pre-registered worst tie-break) and MDF with the same statistics. The plan allows revising the target before any P5 test evaluation, with a Deviations entry.
2. **Report absolute delay next to `d_i` in P5.** This adds a reported quantity; it does not change a definition. The length finding shows that `d_i` alone over-weights short trips.
3. **Expectations for R7.** Most waiting is physical contention. An urgency term can mainly *redistribute* waiting, so it would shrink the tail and the starved share, not total waiting. That is what RQ2 tests, so the gate's finding supports running it, with realistic expectations on cost.

**Alternative:** treat the pass as substantively weak (points 5.1 and 5.2) and take the pre-registered pivot, the infrastructure bottleneck analysis, instead of Stage 1.

**Awaiting approval: proceed to P5 (with or without points 1–2), or pivot.**
