# Metric definitions, reference schedule and scenarios (P2: §4, R5)

**Definitions version 1.1. Frozen 2026-12-04.** *Simulation, synthetic.*

*Version history.* 1.0: the initial freeze. 1.1 (same day, after review of §9): D4 revised with the gridlock check (`docs/simulator.md` §4.1). Its new hold reason `gridlock` is classed as `reservation` waiting, and the scenario simulator check was rerun on the study configuration. No other definition changed. Recorded in the Deviations list of `project_plan.md`.

This document fixes the requirements §4 terms in code before any Stage 0 analysis. It records decision **D6** (denial). Changing a definition, a generator parameter or the scenario set from here on needs a dated entry in the Deviations list of `project_plan.md`. The version constant is `DEFINITIONS_VERSION` in `src/fairness/metrics.py`, and every metric summary carries it.

| Part | Code | Output |
|---|---|---|
| Metrics | `src/fairness/metrics.py` | — |
| `F_i` table | `experiments/p2_free_flow.py` | `results/p2/free_flow.csv`, `free_flow_summary.json` |
| Reference schedule | `src/reference/cpsat.py`, `experiments/p2_reference_schedule.py` | `results/p2/reference/` |
| Scenario generator | `src/data/scenarios.py`, `experiments/p2_scenarios.py` | `results/p2/scenarios/*.json`, `split_manifest.json`, `scenario_index.csv`, `scenario_runs.csv` |
| Tests | `tests/test_metrics.py`, `tests/test_reference.py`, `tests/test_scenarios.py` | — |

## 1. Inputs and units

- The metrics read a **trace** in the P1 schema (`docs/simulator.md` §7): the event records, the per-train summary and the run's end time `t_end`. They also read the network description (with the scenario's release times) and the scenario's restrictions.
- `src/fairness/metrics.py` does not import the simulator or the checker (tested). So the same functions score every policy and the CP-SAT reference.
- Every time is in **seconds**. `d_i` is in **seconds per section**.
- **Trains.** All trains in the network description: the 81 moving trains. The four D1 trains are not in it. They are listed as excluded in every report. **Unfinished trains are always included** (R3).

## 2. Per-train definitions

| Term | Definition (code name) |
|---|---|
| Release time `r_i` | `entry_s` of the train in the scenario: the timetable origin arrival, after the scenario's compression and initial delay. A train cannot enter before it. |
| Free-flow time `F_i` | The sum of the minimum stays on the route: `MinHaltTime` at every station (origin and destination included) plus the rule-D2 run time on every section (`free_flow_s`). This is exactly the travel time of the train alone on the line. Checked by simulation for all 81 trains under both D2 rules (§5). |
| Sections traversed `n_i` | Route length in sections. The full route counts for unfinished trains too, so `d_i` stays comparable across trains. |
| Travel time `T_i` | Finished: `exit_s − r_i`. |
| Delay `D_i` | Finished: `T_i − F_i`. Unfinished or not entered (**censored**): the delay accrued by `t_end`, which is `t_end − r_i` minus the minimum stays already completed (the current one counted up to `t_end`), plus `penalty_s`. The penalty value is D8 (P3). Its default here is 0. |
| Normalized delay `d_i` | `D_i / n_i`. **All fairness metrics use `d_i`.** |
| Hold interval | From a `hold` event of train *i* to the train's next event (`hold`, `enter`, `move` or `exit`), or to `t_end` if there is none. A train is held only after its minimum stay has ended. So hold time never contains dwell or travel time. |
| Waiting `W_i` | The sum of hold intervals **not caused by a disruption**, in three parts (§2.1): `W_policy` + `W_physical` + `W_reservation`. Disruption holds are kept separately as `W_disruption`, which is not part of `W_i`. |
| Waiting spell | The consecutive holds of one train between two of its movements (before entry, or at one resource). The spell's length is the `W` inside it, so disruption time is not counted. |
| **Denial (D6)** | A `hold` record with `feasible_at_start = true`. The train was ready and guard-feasible when it became ready in that decision epoch, and it was not moved in that epoch. The same rule covers both decision interfaces. A central dispatcher denies a train by moving others and ending the epoch. A per-train agent (Khadilkar) denies by answering HOLD. If another move took the train's slot first, it still counts as a denial: another action was chosen. |
| Consecutive denials | The number of denials inside one waiting spell. Only a movement of the train resets it. A hold that was infeasible from the start neither adds to it nor resets it. The run metric is the maximum over all spells and trains. |
| Starvation | A waiting spell longer than `τ`: `starved_i = max spell length > τ` (strict). `τ` is a parameter of every function. Its default is set in P4 (D9), and E3 sweeps 10/20/30 min. |

**Delay decomposition.** In a simulator trace, every train satisfies `D_i = W_i + W_disruption_i` exactly, whether finished or censored (with `penalty_s = 0`). Waiting is the only way a train loses time against free flow. This is tested on the Konkan base run, on runs with closures, and on a hold-everything run. So `W_i` is separated from dwell and travel time by construction: dwell and travel are `F_i`, and everything else is a classified hold.

### 2.1 Classifying a hold

| Part | Hold reason (P1 guard codes) | Meaning |
|---|---|---|
| `policy` | `policy_hold` | The train was feasible at that moment and the policy held it. |
| `physical` | `section_occupied`, `station_full`, `headway` | Resource contention. |
| `reservation` | `reserved_slot`, `no_slot_beyond`, `gridlock` | Held by D4 deadlock avoidance (the slot reservation, and the gridlock check added in v1.1). Kept separate so that G0 can tell avoidance-caused waiting from contention (plan §7). The reason code still tells the two rules apart. |
| `disruption` | `closed`; or a `physical`/`reservation` reason while the blocking resource is under an active restriction | Caused by the scenario's disruption, not by contention. The blocking resource is the next one on the route. For `no_slot_beyond`, the station beyond the section also counts. |

An unknown reason is an error, not a silent default. `policy` holds are never reclassified as disruption: the train could have moved.

Two consequences of the classification:
- **Holds before entry count.** A train released but not yet admitted to its origin station is waiting (spell "before entry").
- **Initial delays are not delay.** `d_i` is measured from the release time `r_i`, which already includes the scenario's initial delay. The initial delay is an input to the dispatcher, not something it caused. If needed, the timetable lateness can be rebuilt from the scenario file (`initial_delay_s`).

## 3. Run-level metrics (requirements §6)

`summarize()` returns these over all trains of one run (censored trains included):

| Metric | Formula |
|---|---|
| `total_delay_s`, `mean_delay_s` | Sum and mean of `D_i`. |
| `mean_d`, `p95_d`, `max_d` | Over `d_i`. The percentile uses linear interpolation (numpy's default method). |
| `gini_d` | Gini of `d_i`: `Σ_k (2k − n − 1) x_(k) / (n Σ x)` over sorted values; 0 if every `d_i` is 0. |
| `direction_gap_d` | mean `d_i` (up) − mean `d_i` (down). Up means increasing station number. |
| `worst_decile_mean_d` | Mean of the largest `⌈n/10⌉` values of `d_i`. |
| `max_W_s`, `mean_W_s` | Over `W_i`. |
| `frac_W_gt_tau` | Share of trains with `W_i > τ` (total waiting, as listed in requirements §6). |
| `frac_starved` | Share of trains with a spell longer than `τ` (the §4 starvation definition). |
| `max_spell_s` | Longest waiting spell. |
| `total_denials`, `max_consecutive_denials` | §2. `total_denials` equals the simulator's `denials` counter (tested). |
| `completion_rate`, `n_censored` | Finished trains / all trains, and the rest. |
| `deadlock`, `status`, `checker_violations` | From the run and the checker. They are passed in, not derived. |
| `W_policy_s`, `W_physical_s`, `W_reservation_s`, `W_disruption_s` | Run totals of the hold classes. |

Decision runtime is measured by the P3 runner, not from the trace.

**Not frozen here** (parameters, not definitions): `τ` (D9, P4), the unfinished-train penalty (D8, P3), and the R8 objective weights.

## 4. Toy traces (unit tests)

`tests/test_metrics.py` checks every metric against hand-computed values:

| Trace | What it covers |
|---|---|
| Toy 1 | One train, free run: `D = 0`, no spells. |
| Toy 2 | Two trains, one section. A **denial** before entry (policy hold, 60 s), then section contention and headway (600 s). A **starvation spell** of 600 s > τ = 300 s, but not with τ = 600 (strict). Gini = 0.5. |
| Toy 3 | Opposing trains and a section closure. Disruption time is excluded from `W`. A denial when the closure ends, then policy denials until the horizon. The train is **censored** (delay accrued 1,860 s, plus the D8 penalty when given). 11 consecutive denials. Direction gap, p95, worst decile. |
| Toy 4 | A station capacity reduction. `no_slot_beyond` holds during the restriction count as disruption, and afterwards as reservation. |

## 5. Free-flow time `F_i`

`results/p2/free_flow.csv`. For every one of the 81 trains, the closed form equals the travel time of a single-train simulation, under both rule (a) `min` and rule (b) `min_tt`: **0 mismatches** (also a test).

## 6. CP-SAT reference schedule

*Reference only. It is not a policy, and `d_i` is measured against `F_i`, never against this schedule.*

- **Model** (`src/reference/cpsat.py`). Time is in minutes, since all data is in whole minutes. For each train and route resource *j*, an entry time `s_j ≥ release` and `s_{j+1} ≥ s_j + stay_j`. The destination is left exactly `stay` after arrival. Each occupancy is an interval `[s_j, leave + headway)`. Sections use no-overlap (capacity 1), stations use cumulative capacity. This is the same capacity and headway rule the checker uses. The D4 reservation rule is not imposed, because a complete timed schedule cannot deadlock.
- **Objective: deviation from the desired timetable.** The sum over trains and stations of the arrival lateness `max(0, arrival − TTArr)`, in minutes. Early arrivals are not penalised. They are possible wherever the timetable is slower than the minimum.
- **Solve.** Deterministic: 8 workers, interleaved search, a deterministic-time limit, seed 0. Warm start from the P1 greedy dispatcher's trace (critical-first, reservation on).
- **Result** (`results/p2/reference/solver_log.json`): status **FEASIBLE** (not proven optimal) after a deterministic-time limit of 120 (928 s wall). Objective **239,270 min** of total arrival lateness, best bound 113,419 min, **gap 52.6 %**. For comparison, the greedy warm start scores 249,254 min (the solver improves it by 4.0 %), and the free-flow lower bound (each train alone) is 90,704 min.
- **Feasibility.** The schedule is written as a P1 trace (`reference_trace.jsonl`) and passes the independent checker: **0 violations** (route, minimum time, capacity, headway and summary all clean).

The gap is large because the lower bound is weak, not necessarily because the schedule is poor. The bound is only slightly above the free-flow lower bound (the lateness each train would have alone on the line). The plan's risk table anticipated this: time limit, recorded gap, reference use only.

## 7. Scenarios (R5)

**Generator** (`src/data/scenarios.py`, version 1.0). Every scenario applies all four R5 disruption types to the base Konkan description. Priorities are never changed (all equal).

| Disruption | Rule |
|---|---|
| Higher release density | Entry times compressed towards the first entry: `t0 + (entry − t0)·c`, `c ~ U(0.70, 1.00)`, rounded to the minute. |
| Initial delays | Each train with probability `p ~ U(0.10, 0.30)` gets `Exp(mean 15 min)`, rounded up to whole minutes and capped at 90 min. Applied after compression. |
| Station capacity reduction | One station loses one track (`capacity − 1`, at least 1) for `U{60..240}` min. |
| Section closure | One section has capacity 0 for `U{30..120}` min. |

A restriction window starts when a randomly chosen train that uses that location would reach it in free flow (after compression and delay), minus `U{0..30}` min. So every window meets traffic.

**Splits: held out by disruption location and seed.**
1. With the fixed `POOL_SEED = 20261204`, the 59 stations and 58 sections are each shuffled once and partitioned 40/20/40 % into disjoint **train / val / test location pools**.
2. A scenario draws its station and its section only from its own split's pools.
3. Seeds come from disjoint ranges: train `10000+k`, val `20000+k`, test `30000+k`.

| Split | Scenarios | Seeds |
|---|---|---|
| train | 40 | 10000–10039 |
| val | 20 | 20000–20019 |
| test | **40** | 30000–30039 |

`results/p2/split_manifest.json` lists the pools, the seeds and the locations actually used. Its checks are all true: pools disjoint, test locations disjoint from train ∪ val, test seeds disjoint, val and train locations disjoint, ≥ 30 test, ≥ 60 in total. Every scenario file carries `label: "simulation, synthetic"`. The stored files are the frozen set. A test regenerates them and compares them byte for byte.

**Simulator check** (`results/p2/scenario_runs.csv`). Each scenario was run with the P1 test driver (greedy dispatcher, critical-first) on the **study configuration** `STUDY_SIM_CONFIG` (slot reservation plus gridlock check, D4 revised), and each run was replayed once.

| Outcome | Count |
|---|---|
| completed | **100** |
| deadlock | 0 |
| horizon | 0 |
| checker violations | 0 in all 100 |
| replay byte-identical | 100/100 |

Only run status, unfinished trains, counters and checker results were recorded. **No delay or fairness numbers were computed on scenario runs**, so nothing baseline-like is seen before the P4 pre-registration (D9).

**History: deadlocks under the P1 rule.** The first run of this check (v1.0) used the P1 rule, slot reservation only. It gave 87 completed and **13 deadlocked** (train 10, val 0, test 3), all flagged, with the checker clean. The generator was not the cause:
- 5 of the 13 also deadlock with both restrictions removed, from compression and initial delays alone.
- The deadlock rate does not rise with compression.

These were gridlocks the reservation rule does not prevent. Stations on both sides of sections filled with trains facing each other. In one case every station from stn17 to stn30 was full, and in 8 of the 13 the stuck trains sat between stn14 and stn21. This is the same mechanism as the notebook's HYP-3 deadlock (P1). The decision (§9, option B) was to add the gridlock check.

**Comparison** (`experiments/p2_deadlock_avoidance.py`, `results/p2/deadlock_avoidance_summary.csv`). Four simulator test drivers on every case. Deadlocks per driver:

| Cases | P1 rule (reservation) | Study rule (reservation + gridlock) |
|---|---|---|
| 100 R5 scenarios | 13, 14, 13, 13 | **0, 0, 0, 0** |
| 10 perturbed Konkan (D3) | 0, 0, 0, 0 | 0, 0, 0, 0 (identical traces) |
| 10 perturbed HYP-3 (D3) | 1, 1, 2, 1 | **0, 0, 0, 0** |
| Checker failures | 0 | 0 |

The stricter rule does not add waiting. On the 100 scenarios with the critical-first greedy driver, avoidance holds fall from 342,926 to 43,380, and all holds from 1,024,720 to 765,076, because trains no longer sit in gridlocks until the run is stopped. The gridlock check never triggers on the 10 perturbed Konkan timetables, so the P1/D3 replication numbers are unchanged. Cost: scenario runs take about 2.5 times longer (about 0.85 s instead of 0.35 s each).

## 8. Plan checklist (P2)

- [x] The CP-SAT schedule passes the P1 checker. Status and gap are recorded (§6).
- [x] The metric functions match hand-computed values on four toy traces, including one with a denial and one with a starvation spell (§4).
- [x] The closed-form `F_i` equals the single-train simulation for every train (§5).
- [x] The split manifest shows that test shares no disruption location or seed with train or validation (§7).
- [x] At least 30 test scenarios (40).
- [x] Every scenario runs to completion in the simulator: 100/100 on the study configuration. Under the P1 rule, 87 completed and 13 were flagged as deadlocked (§7).
- [x] This document is tagged (version 1.1; the change from 1.0 is in the Deviations list).

## 9. Decisions taken at the P2 review

1. **Deadlocks under D4: option B taken (2026-12-04).** The guard gained the gridlock check on top of the slot reservation, as the switchable `gridlock_check`, which is on in `STUDY_SIM_CONFIG` for every study run from P2 on. `SimConfig()` keeps the P1 rule for reproducing P1. Acceptance test: 0 deadlocks on the scenarios without more avoidance waiting. It passed (§7). The alternative was option A: keep D4 and report deadlocks per policy.
2. **Location pools** are random, not contiguous, so all three splits cover the whole line. A contiguous split would confound test performance with geography, for example the stn14–stn21 hot spot seen under the P1 rule.
