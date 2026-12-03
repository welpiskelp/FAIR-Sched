# Data validation (P0, R1)

*Konkan corridor. Simulation, synthetic. Written 2026-12-04.*

Every number here comes from `python -m experiments.p0_data_validation`, which writes `results/p0/` (`summary.json` plus the CSVs named below). Loader and itinerary tests are in `tests/test_loader.py` and `tests/test_itinerary.py`. This document records decisions **D1**, **D2** and **D3**. Changing any of them later needs a dated entry in the Deviations list of `project_plan.md`.

## 1. Inputs

| File | Path |
|---|---|
| Config | `data/Konkan/Konkan.cnf` |
| Stations | `data/Konkan/Konkan-Station-Data.csv` |
| Sections | `data/Konkan/Konkan-Section-Data.csv` |
| Timetable | `data/Konkan/Konkan-Timetable.csv` |
| Perturbed timetables | `data/Konkan/perturbed_timetables/Konkan-Timetable-{1..10}.csv` |

The folder is `data/Konkan/` (capital K). The loader (`src/data/loader.py`) opens every file read-only. The SHA-256 hashes of all 14 files are identical before and after loading (`test_data_hashes_unchanged_by_loading`, and `data_unchanged_after_loading: true` in `summary.json`). The hashes are recorded in `results/p0/run_metadata.json`.

## 2. Structure checks

| Check | Result | Enforced by |
|---|---|---|
| `.cnf` counts vs CSVs | 59 stations, 58 sections, 85 trains: **match**. Timetable has 2,709 rows. | loader raises on mismatch; `test_cnf_counts_match_csvs`, `test_count_mismatch_rejected` |
| `start_time` | Raw value `2016-04-15  11:15:00 ` (two spaces, trailing space) parses to `2016-04-15 11:15:00`. | `parse_time` collapses whitespace; `test_start_time_parsed_defensively` |
| `deadlock_patience` | 100. Its exact meaning is fixed in the P1 simulator doc. | — |
| Topology | One linear line `stn01 … stn59`. Every consecutive pair of records in a route is between adjacent stations, in one direction. | `line_order` and `build_itineraries` raise otherwise |
| Section capacity | All 58 sections have capacity **1**. | `validate_konkan`; `test_capacities` |
| Station capacity | 2 (26 stations), 3 (28), 4 (3), 6 (2). | `test_capacities` |
| Constant columns | `ArrFlag` = `DepFlag` = `P`, `Loop` = 0, `Secn` = 0 on every row. Loaded, asserted, not modelled. | loader raises; `test_constant_columns_asserted` |
| Whole minutes | Every timestamp is a whole minute. Times are stored as minutes since `start_time`. | loader raises |
| Halt times | `TTHaltTime = TTDep − TTArr` on every row, and `TTHaltTime = MinHaltTime` on all 2,709 rows. | `test_halt_times` |
| Timespan | `2016-04-15 11:15` (the first origin arrival, equal to `start_time`) to `2016-04-17 12:54`: 49.65 h. | — |
| Priority | All 85 trains have priority 1. | `test_all_priorities_equal` |
| Direction | 41 up, 40 down (up = increasing station number), plus the 4 single-record trains (D1). | `test_directions` |
| Trip length | 1 to 58 sections, median 27, mean 32.4. 2,624 traversals in total. | `test_total_sections` |

**Entry hour** (for R6) is the clock hour of `TTArrTime` at the origin. All 24 hours except 1 and 4 occur. Counts are in `summary.json` (`entry_hours`).

## 3. `TTRunTime` semantics and the `MinRunTime` finding

### 3.1 What `TTRunTime` means

`TTRunTime` on row *i* is the timetabled run time **from** station *i* to the next station on the route:

> `TTRunTime(i) = TTArr(i+1) − TTDep(i)` on **2,624 of 2,624** consecutive pairs (100%).

On the last row of every train, `TTRunTime = MinRunTime = 0`. `MinRunTime` sits on the same row, so it is the minimum run time from station *i* to station *i+1*. This is checked by `test_tt_run_time_is_run_from_this_station`.

### 3.2 The timetable is faster than the "minimum"

| Measure | Value |
|---|---|
| Traversals with `TTRunTime < MinRunTime` | 1,639 of 2,624 (**62.5%**) |
| … with `=` / `>` | 302 (11.5%) / 683 (26.0%) |
| Rows with `TTRunTime < MinRunTime` | 60.5% of 2,709 |
| `TTRunTime − MinRunTime` | median −1 min, IQR −4 to +1, range −18 to +72 (`run_time_diff_hist.csv`) |

Example (train 30001, the first row of the timetable): it departs `stn28` at 05:00 and arrives at `stn27` at 05:10, so `TTRunTime` = 10. Its `MinRunTime` is 14.

**The row-offset explanation is ruled out.** Comparing `TTRunTime(i)` with the `MinRunTime` of the next or the previous row instead still gives 59.3% and 57.6%, and §3.1 already shows that `TTRunTime` is aligned with its own row.

**Stopping makes little difference.** The share of `TTRunTime < MinRunTime` by stop pattern at the two ends of the traversal:

| Pattern | Traversals | `TT < Min` |
|---|---|---|
| pass → pass | 1,453 | 58.7% |
| stop → pass | 387 | 62.8% |
| pass → stop | 386 | 64.8% |
| stop → stop | 398 | 73.6% |

If `MinRunTime` were "pure running time without acceleration allowances", stopping trains would show it least often. They show it most often.

**Per train** (`run_time_by_train.csv`): total timetabled run time / total `MinRunTime` has median 0.928, IQR 0.89–0.98, range 0.667–2.25. It is below 1 for 64 trains, equal to 1 for 5, and above 1 for 12. The five ratios above 1.2 are all one-section trips (20017, 20018, 30021, 30022, 30044).

**Per section and direction** (`run_time_by_section_direction.csv`): all 116 section-direction groups have at least two trains. In **every one of them** trains have different `MinRunTime` values (4 to 10 distinct values per group). The share with `TT < Min` ranges from 4.2% to 100% across groups (median 66.7%).

**`MinRunTime` is a property of the train.** For each traversal, divide `MinRunTime` by the median for that section and direction. That ratio is nearly constant within a train (mean within-train SD 0.032) and varies widely between trains (SD of the train means 0.291, range 0.80 to 2.13). So `MinRunTime` ≈ section base time × a train-specific speed factor. The timetable then schedules most trains a little faster than their own minimum.

### 3.3 Decision D2: the enforced run time

**Decision: rule (a). The simulator enforces `MinRunTime` (and `MinHaltTime`). The timetable gives desired times only.** Rule (b), `min(TTRunTime, MinRunTime)`, is the pre-registered sensitivity check in P4. Rule (c), `TTRunTime`, is not used.

Why:
1. Nothing in the data suggests `MinRunTime` is wrong. It is aligned with its row (§3.1), structured (section base × train factor, §3.2) and never altered in the perturbed timetables (§6). The timetable is the less physical of the two.
2. Rule (a) is what the baseline notebook does (`load_instance(timing="min")`). The Khadilkar port can then be checked against the notebook's numbers in P1/P3.
3. Rule (c) would make the simulator accept run times that the data calls below the minimum on 62.5% of traversals.
4. Rule (b) mixes two sources per traversal. It is kept as the sensitivity rule so that P4 can show whether conclusions depend on D2.

**Consequence.** Under (a), the desired timetable cannot be met on ~62% of traversals, even with the line empty. So **delay is measured against the free-flow time `F_i` under rule (a), not against the timetable.** `F_i` is formally defined in P2. The itinerary builder already provides the free-flow schedule (`Itinerary.free_flow_schedule`): enter the origin at `TTArr`, halt `MinHaltTime` at every station (origin and destination included, as in the notebook), and run `MinRunTime` on every section.

Code: `src/data/itinerary.py` (`PRIMARY_RUN_TIME_RULE = "min"`, `SENSITIVITY_RUN_TIME_RULE = "min_tt"`, `enforced_run_time`).

## 4. Exclusion policy (decision D1)

**Excluded from all metrics: trains `30051`, `30052`, `30053`, `30054`.** Each has a single timetable record at `stn01`, so it never enters a section and has no trip. The itinerary builder returns them in `Itineraries.excluded` with the reason (`results/p0/excluded_trains.csv`). They are listed in every report rather than silently dropped.

**Analysed: 81 trains** (41 up, 40 down), 2,624 traversals.

No other train is excluded. Unfinished trains (P1 onward) are **not** excluded. They stay in every metric with a status flag (R3), and the penalty is decided in P3 (D8).

## 5. Timetable conflicts

How far the desired schedules are from feasible, counting capacity conflicts on intervals `[start, end)` in minutes. A section is occupied from departure at one end to arrival at the other, and a station from arrival to departure. Code: `src/data/conflicts.py`. Per-resource numbers: `results/p0/conflicts_by_resource.csv`.

| Schedule | Section conflicts (entries over capacity) | Conflicting train pairs (opposing) | Excess train-minutes on sections | Sections affected | Station conflicts |
|---|---|---|---|---|---|
| Raw timetable (TT times) | **401** | 428 (299) | 3,065 | 58 / 58 | **0** |
| Free flow, rule (a) `MinRunTime` | **533** | 585 (327) | 4,606 | 58 / 58 | **0** |
| Free flow, rule (b) `min(TT, Min)` | 458 | 496 (290) | 3,171 | 58 / 58 | 0 |

- **The raw timetable is not conflict-free.** Every section has at least one conflict. The worst is `stn07–stn08` with 16 over-capacity entries. 299 of the 428 conflicting pairs are head-on (opposing directions on a single-track section). The other 129 are same-direction trains sharing a capacity-1 section. Example: train 30034 occupies `stn29→stn28` from 07:40 to 08:25 on 2016-04-16, and train 30005 enters `stn28→stn29` at 08:23.
- **Station capacity is never exceeded** in any variant. This holds even when a zero-halt pass-through is made to hold its station slot for one minute (variants `*_pass_holds_1min` in `summary.json`).
- Under rule (a), the schedule that the conflict count applies to is the free-flow one, with **533** section conflicts. This is the contention that dispatch policies must resolve. It confirms that the timetable is a *desired* schedule, and that a conflict-free reference must come from CP-SAT (P2).

## 6. Provided perturbed timetables (decision D3)

`results/p0/perturbed_timetables.csv`:

- All 10 files have the same 2,709 (train, station) keys and the same routes as the base timetable, but rows are **sorted by train ID** (the base is not). They must be matched by key, not by row position.
- Arrival/departure times differ from the base on 92.2% to 99.0% of rows. `MinRunTime` and `MinHaltTime` are never changed.
- **Priorities are reassigned:** of the 81 moving trains, 4 have priority 1, 27 have priority 2 and 50 have priority 3 (in all 10 files). The 4 single-record trains get priority 3.

**Decision D3:** the perturbed timetables are used **only** to check the simulator and the Khadilkar replication against the notebook (P1 reservation on/off, P3 port). They are **not** R5 scenarios, because they break the equal-priority premise of RQ1 and do not contain R5's disruption types. R5 scenarios are generated by our own seeded generator in P2.

## 7. Plan checklist (P0)

- [x] Counts in `.cnf` match the CSVs (test).
- [x] All section capacities are 1, and the constant columns are asserted (test).
- [x] `TTRunTime` semantics and the `MinRunTime` rule written down with numbers and examples. D2 is stated (§3).
- [x] The exclusion policy names the excluded trains (4: 30051–30054) and states the analysed count (81) (§4).
- [x] Timetable conflict count reported (§5).
- [x] Data file hashes are identical before and after loading (test).
