# Simulator, guard and checker (P1: R2, R3)

*Simulation, synthetic. Written 2026-12-04. Records decisions D4 and D5 and the meaning of `deadlock_patience`.*

| Part | Code |
|---|---|
| Network description (shared input) | `src/data/network.py` |
| Simulator | `src/sim/simulator.py`, `src/sim/instance.py` |
| Guard | `src/sim/guard.py` |
| Reference drivers (test policies) | `src/sim/policies.py` |
| Independent checker | `src/checker/check.py` |
| E1 tests | `tests/test_sim_e1.py` |
| Reservation experiment | `experiments/p1_e1_reservation.py` → `results/p1/` |

## 1. Decisions

| ID | Decision |
|---|---|
| **D4** Deadlock avoidance | The notebook's **slot-reservation rule** is part of the shared guard, and it is **on by default for every policy** (`SimConfig.reservation=True`). When a train moves into a section, the station beyond must have a free, unreserved track, and the train reserves it. That reservation is consumed when the train arrives. Reserved tracks count as taken for every other train. Switching it off is for diagnostics only. |
| **D4 revised (P2)** | Study runs from P2 on use `STUDY_SIM_CONFIG`: the slot reservation **plus the gridlock check** (`SimConfig(gridlock_check=True)`, §4.1). The reservation alone still let full stations face each other (P2: 13/100 scenarios deadlocked under the greedy driver). `SimConfig()` keeps the P1 rule, so P1 results stay reproducible. See the Deviations list in `project_plan.md`. |
| **D5** Time resolution | **Integer seconds.** The data is in whole minutes (P0), and the network description multiplies by 60. All trace times are seconds. |
| `deadlock_patience` | The `.cnf` value (Konkan: 100) is the number of **consecutive decision epochs in which nothing moved (no entry, move or exit) and no ready train had a guard-feasible move**. Epochs while any restriction window is active are not counted, so a long closure is not mistaken for a deadlock. With the 60 s hold step, 100 epochs is 100 simulated minutes in which no movement was possible. |

Two choices are carried over from the notebook, which the P1 reproduction depends on:
- **Headway.** A track that a train has just left stays blocked for `headway_s` = 60 s (the notebook's `safety = 1` minute). It applies to stations and sections.
- **Hold step.** A ready train that does not move (it is held, or its move is rejected) wakes up again after `hold_step_s` = 60 s (the notebook's `halt_step = 1` minute).

## 2. Model

- **Resources.** The line alternates stations and sections. Station *i* is resource `2i`, and section *k* (between stations *k* and *k+1*) is resource `2k+1`. In traces and the checker, resources appear by name: `stn05` for a station and `stn05|stn06` for a section, with the lower line position first.
- **Capacity.** A resource holds at most `capacity` trains. Konkan sections have capacity 1 and are shared by both directions. **Restrictions** lower a resource's capacity during `[start_s, end_s)`. Capacity 0 is a closure. Trains already inside a resource are never evicted.
- **Trains.**
  - A train enters its origin station no earlier than `entry_s` (the TT arrival at its origin).
  - It stays at least `min_stay` on each resource. That is the minimum halt at stations, and the rule-D2 run time on sections.
  - It then moves to the next resource on its route. Route continuity holds by construction.
  - After its minimum halt at the destination, it leaves the line automatically.
- **Copyable state.** All mutable state, including the seeded `random.Random`, is in `SimState`. `Simulator.copy()` deep-copies the state and shares the immutable instance and guard. A copy evolves independently (tested).
- **Determinism.** No wall-clock time, no unordered iteration over sets in the output, and fixed tie-breaks. The same instance, config, seed and policy give a **byte-identical** trace (tested; every P1 run is replayed once).

## 3. Decision interface

Every train has a wake-up time: its entry time, the end of its minimum stay, or the end of a hold. A **decision epoch** is the earliest pending wake-up time `t`. At each epoch:

1. Trains whose destination halt has ended exit automatically.
2. The simulator exposes the **ready trains**: awake, not finished, not at their destination, and not yet decided in this epoch.
3. The policy calls these any number of times:
   - `move(i)`: the guard validates the move. An accepted move is committed immediately. A rejected move is logged as a `reject` event with its reason code, and the train is held.
   - `hold(i)`: the train waits until `t + hold_step_s`.
4. `end_epoch()` holds every ready train still undecided, updates deadlock detection, and advances to the next epoch.

A train that enters a resource with zero minimum stay (a pass-through station) is ready again in the same epoch. So it can run through, as in the notebook.

**Both decision interfaces use this loop:**
- **Central dispatcher.** The policy picks one train at a time among the ready trains (e.g. `GreedyDispatcher`). It returns `None` to end the epoch.
- **Per-train move or halt (Khadilkar).** `PerTrainAdapter` takes the ready trains one at a time in a fixed order (critical-first by default) and asks the agent MOVE or HOLD for each. An infeasible MOVE is rejected by the guard and the train is held. The notebook does the same thing: it penalises the move and reverses it to a halt.

**Critical-first order** (Khadilkar 2017, as in the notebook): fewest free tracks at the train's current resource first, with trains not yet on the line last. Then priority value, then the time the train became ready, then train index.

**Denial records (for D6, frozen in P2).** Every hold is logged with:
- `feasible`: the guard's verdict at the moment of the hold;
- `feasible_at_start`: whether the train was guard-feasible when it first became ready in this epoch;
- `reason`: `policy_hold` if it was feasible, otherwise the guard's reason code.

The counter `denials` counts holds with `feasible_at_start = true`. This is the D6 proposal: ready, guard-feasible, and not moved at that epoch.

## 4. Guard

`Guard.check(state, train, t)` runs the checks below in order. The first failure is the reason code. Physical reasons come before reservation reasons, so **holds caused by the reservation rule are separable from contention holds**. The plan's risk table requires this for `W_i`.

| Code | Kind | Meaning |
|---|---|---|
| `finished` / `not_ready` / `at_destination` | state | The train cannot move now. |
| `closed` | physical | The next resource has effective capacity 0. |
| `section_occupied` | physical | The next section has no free track. |
| `station_full` | physical | The next station has no free track. |
| `headway` | physical | A track is free, but it was released less than `headway_s` ago. |
| `reserved_slot` | reservation (D4) | The only free tracks at the next resource are reserved by trains heading for it. |
| `no_slot_beyond` | reservation (D4) | The next resource is a section, and the station beyond it has no free, unreserved track. |
| `gridlock` | avoidance (D4, revised in P2) | After the move, some train on the line would be stuck for good (§4.1). Only with `gridlock_check`. |

### 4.1 Gridlock check (D4 revised in P2)

The check runs after the reservation checks, on an abstract **station-level** copy of the occupancy. It uses base capacities and ignores time, headway and restrictions, because those pass.
- A train inside a section counts as already holding a track at the station it is running to. It reserved that track under D4.
- A train at a station targets the next station on its route.
- A train can eventually move if its target station has a free track, or if one of the trains holding a track there can eventually move.

The check finds every train that can eventually move by starting from the trains that can move now. If any train on the line is left over, the move is rejected with reason `gridlock`. A leftover train waits, through a closed chain of full stations, on itself. A move into a section is judged at the train's arrival at the station beyond, because once in the section it cannot avoid arriving there. Trains at their destination leave, and trains not yet on the line hold nothing. Results are cached on the abstract state.

This is a check against gridlock *now*, not a proof that no gridlock can form later. In P2 it removed every deadlock: 0 in 400 scenario runs (4 drivers), 0 in the 10 perturbed Konkan timetables and 0 in the 10 perturbed HYP-3 timetables, against 13–14/100 scenario deadlocks and 1–2/10 on HYP-3 with the P1 rule, depending on the driver (`results/p2/deadlock_avoidance_summary.csv`). A deadlock is still detected and reported as before if one ever forms.

`PermissiveGuard` accepts every move. It exists only for the mutation tests.

## 5. Deadlock detection and run end

- **`completed`**: every train has left the line.
- **`deadlock`**: after `deadlock_patience` stalled epochs (§1). A `deadlock` event records the detection time, the time of the last movement (`since`) and the list of unfinished trains. The run stops.
- **`horizon`**: the clock passed `horizon_s` (default: last entry + 72 h). For example, this happens when a policy holds feasible trains forever. That is not a deadlock, because moves were possible.

**Unfinished trains are never dropped.** The per-train summary lists every train with status `finished`, `unfinished` (on the line) or `not_entered`. The checker verifies that this summary agrees with the events.

**Limitation (partial deadlocks).** A deadlock among a few trains is detected only once the whole line has stalled for `deadlock_patience` epochs, because any movement elsewhere resets the counter. In Konkan without reservation, detection therefore comes 41–46 h into the run, although the stuck trains stopped earlier. The status and the unfinished trains are still reported, and nothing is silent. If P2/P3 need the onset time, it can be recovered from the trace (the last move of each unfinished train).

## 6. Checker

`src/checker/check.py` imports nothing from `src.sim`, and a test parses its imports to keep it that way. Its inputs are:
- the network description, which it parses itself;
- the restrictions;
- the headway;
- the trace records.

It replays `enter`, `move` and `exit` events in trace order on its own occupancy model.

| Code | Violation |
|---|---|
| `route` | Entry anywhere but the origin, a move to anything but the next resource on the route, an exit other than from the destination, or an unknown train. |
| `early_entry` | Entry before `entry_s`. |
| `min_time` | The train left a resource before its minimum stay. |
| `time_order` | Event times decrease. |
| `section_exclusivity` | A section holds more trains than its (effective) capacity. |
| `station_capacity` | A station holds more trains than its (effective) capacity. |
| `closure` | A train entered a resource during a closure. |
| `headway` | A train entered a track released less than `headway_s` ago. Checked only if `headway_s` is given. |
| `summary` | A train is missing from the per-train summary, or the summary contradicts the events. |

## 7. Trace schema (version 1.0)

JSON lines, one record per line, with keys sorted and no spaces. All times are seconds since the corridor's `start_time`.

| `rec` | Fields |
|---|---|
| `header` (first line) | `schema`, `instance`, `seed`, `config` (SimConfig), `guard`, `policy`, `time_unit` = `"s"`, `label` = `"simulation, synthetic"` |
| `event` | `t`, `ev`, `train`, plus the fields for that event kind (below) |
| `train` (one per train) | `train`, `status` (`finished` / `unfinished` / `not_entered`), `entered_s`, `exited_s`, `last_resource` |
| `end` (last line) | `status` (`completed` / `deadlock` / `horizon`), `t_end`, `counters` |

| `ev` | Extra fields |
|---|---|
| `enter` | `to` (origin station) |
| `move` | `from`, `to`, `reserve` (station reserved under D4, or null) |
| `exit` | `from` (destination station) |
| `hold` | `at` (current resource, null before entry), `reason`, `feasible`, `feasible_at_start` |
| `reject` | `to`, `reason` (a guard rejection of a proposed move) |
| `deadlock` | `since` (time of the last movement), `unfinished` (train IDs) |
| `horizon` | `horizon_s` |

The counters are `epochs`, `entries`, `moves`, `exits`, `holds`, `rejections`, `rejected_<reason>` and `denials`.

## 8. Not in P1

- Fault injection (R9, P6). The guard always sees the true state.
- Metric definitions such as `W_i`, `d_i`, starvation and denial (P2). The trace carries the raw facts these need.
- FCFS, MDF and RL baselines (P3). The policies in `src/sim/policies.py` are simulator test drivers.
