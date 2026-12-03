# E1 report: simulator and checker verification (P1)

*Simulation, synthetic. Written 2026-12-04.*

**Result: E1 passes.** There are zero committed violations across all cases, replays are byte-identical, and deadlocks are detected and reported with reservation on and off. The notebook's reservation result is reproduced exactly.

Reproduce:
```bash
python -m pytest                              # 57 tests, including tests/test_sim_e1.py
python -m experiments.p1_e1_reservation       # -> results/p1/
```

Defaults throughout: headway 60 s, hold step 60 s, `deadlock_patience` 100 epochs, reservation on (D4), critical-first greedy dispatcher. Model and definitions are in `docs/simulator.md`.

## 1. Hand-checkable cases (`tests/test_sim_e1.py`)

Each case asserts the full list of movements, with times worked out by hand. Each trace also goes through the independent checker. A–D are stations with the given number of tracks. Sections have 1 track and a 600 s run unless stated otherwise.

| Case | Set-up | Expected and observed |
|---|---|---|
| Opposing trains, one section | A(2)–B(2). T1 A→B and T2 B→A, both at t=0. | T1 takes the section at 0. T2 waits at B (`section_occupied`, then `headway` at 600) and enters at 660 (release at 600 + 60 s headway). Finishes at 1260. Same result with reservation off. |
| Full station, reservation on | A(1)–B(1)–C(1). T2 holds B from 0 to 1800. T1 A→C enters at 60. | T1 waits **at A** (`no_slot_beyond`) and enters A–B at 1860. Exits C at 3060. |
| Full station, reservation off | Same. | T1 enters A–B at 60 and waits **at the end of the section** (`station_full`) until 1860. Exits C at 2760. The waiting location is what differs. |
| Blocked section | A(1)–B(1). A–B closed during [0, 1800). Patience lowered to 5. | T1 is held 30 times with `closed` and enters at 1800. No false deadlock, because closure epochs are not counted. |
| Station capacity reduction | B(2) reduced to 1 during [0, 900). T2 occupies B. | T1 is held with `no_slot_beyond` until 900, then leaves A. Without the reduction it leaves at 0. |
| Circular dependency (the HYP-3 case) | A(1)–B(1)–C(1)–D(1). T1 holds B going up, T2 holds C going down, and section B–C is empty. | **Deadlock with reservation on and off.** It is detected after exactly 100 stalled epochs. Both trains are reported `unfinished`. Checker: 0 violations, since a deadlock is not a safety breach. |
| Head-on convoy | A(1)–B(1)–C(2). T1 A→C and T2 C→A, both at 0. | **Reservation off: deadlock**, because both enter their sections facing B. **Reservation on: completes**: T2 waits at C (`no_slot_beyond`) until T1 has passed, and finishes at 2460. |
| Policy that never moves | Opposing case with `HoldAll`. | Stops at the horizon with status `horizon`, not `deadlock`, because moves were possible. All trains are listed `not_entered`. |
| Per-train interface | Opposing case with always-move. | Infeasible tries are logged as `reject` events (`section_occupied`, `headway`), and the counter matches. |
| Min times and entry time | A train with a 300 s halt, a 420 s run and entry at 120. | Enters at 120, leaves A at 420, arrives at 840, exits at 900. |
| Denials | Two trains on the same side want the same section at 60. | The loser has one hold with `feasible_at_start = true`, `feasible = false`, `section_occupied`, so the denial count is 1. In the opposing case it is 0. |
| HYP-1, HYP-2 smoke | Real fixtures, reservation on and off. | All complete, with 0 violations. |

## 2. Simulator and checker guarantees

| Plan check (P1) | Evidence | Result |
|---|---|---|
| Zero committed violations across all E1 cases | Checker on every case above, on 40 Konkan runs and on 40 HYP-3 runs | **0 violations** |
| Replays are byte-identical for every seed | `test_replay_is_byte_identical` (seeds 1–3, random-order dispatcher). Every experiment run replayed once (`replay_identical` column). | **80/80 identical.** Different seeds give different traces. |
| Deadlocks detected and reported, never silent, reservation on and off | Circular case (on and off), convoy (off), 10 Konkan runs (off), 1 HYP-3 run (on) | All end with status `deadlock`, a `deadlock` event and the list of unfinished trains |
| Mutation test: the checker reports a broken guard | `PermissiveGuard` + greedy on the convoy, which gives capacity violations. `PermissiveGuard` + force-all on a toy, which gives `min_time`, `early_entry` and `section_exclusivity` violations. The same force-all policy under the real guard gives 0. Tampered traces (a dropped move, a hidden exit, a train missing from the summary) are caught as `route` and `summary`. | **Caught** |
| State copy evolves independently | `test_state_copy_evolves_independently`: copy at decision 300, run the copy to the end, and the original is unchanged. Continuing the original gives the same trace. A copy driven by a different policy diverges. | **Pass** |
| Unfinished trains stay in the output with a status flag | The per-train summary always lists every train. The checker's `summary` code checks it against the events. | **Pass** |
| The checker is independent | `test_checker_does_not_import_simulator` parses `src/checker/*.py` imports | **Pass** |

## 3. Reservation on vs off: 10 provided perturbed Konkan timetables

The perturbed timetables are used for replication only (D3). Rule D2 (a) applies. Seed is 100 + k, as in the notebook's `evaluate`. J is the notebook's objective (Khadilkar 2018, Eq. 2): the priority-weighted delay per departure against the free-flow due times, in minutes. Data: `results/p1/e1_reservation_runs.csv` and `e1_reservation_summary.csv`.

| Corridor | Reservation | Deadlocks (ours) | Deadlocks (notebook) | Mean J, completed runs (ours) | Mean J (notebook) |
|---|---|---|---|---|---|
| Konkan | off | **10/10** | 10/10 | — | — |
| Konkan | on | **0/10** | 0/10 | **27.47** | 27.47 |
| HYP-3 | off | 0/10 | 0/10 | 1.87 | 1.87 |
| HYP-3 | on | **1/10** (k = 7) | 1/10 | **2.46** | 2.46 |

- **The notebook's numbers are reproduced exactly**, with critical-first order. Both drivers give identical outcomes on all 40 (corridor, timetable, reservation) combinations: the central `greedy_dispatcher` and the notebook-style `per_train_always_move`. The per-train driver only adds guard rejections for its infeasible tries: 61,633 over the 10 Konkan runs with reservation, and 385,003 without.
- **Konkan with reservation:** per-timetable J ranges from 24.41 to 30.28. All 81 trains finish in every run.
- **Konkan without reservation:** 24 to 55 trains are left unfinished per run. Detection comes at 2,461–2,782 simulated minutes, because a partial deadlock is only declared once the rest of the line has stalled (`docs/simulator.md` §5).
- **HYP-3, k = 7, reservation on:** at the end, India (3 tracks, 3 up trains) and Juliet (3 tracks, 3 down trains) face each other across the empty India–Juliet section. Each train needs a slot at the other station, so none can move. This is the circular-dependency case of §1. Reservation does not prevent it. Reservation-off runs avoid it on this instance (0/10). 38 trains are unfinished, and it is detected at 2,973 min.
- **No violations, and every replay is identical**, in all 80 runs.
- Runtime: about 0.3 s per Konkan run, and about 0.2 s per HYP-3 run.

**Consequence for the plan (D4 confirmed):** without reservation, greedy dispatching on Konkan always deadlocks, and with it, it never does. So reservation stays on for every policy. Otherwise baseline comparisons would measure deadlock behaviour instead of fairness. Holds caused by reservation are logged with their own reason codes (`reserved_slot`, `no_slot_beyond`), so P2/P4 can separate them from contention waits.
