# P6 protocol: observation faults (R9, R10, E5) and the RQ3 verdict

*Simulation, synthetic. Written 2026-12-06, before the age-aware RL is trained and before any E5 test run. The G1 verdict and its P5b addendum stay as recorded (`docs/g1_report.md`, `docs/g1b_report.md`). Changes after this go in the dated Deviations list of `project_plan.md`.*

## 0. What has been looked at

**Earlier phases:** the test scenarios were evaluated in P3, P4, P5 and P5b, all for other questions. E5 asks a new question (RQ3) and has its own single, logged test evaluation (§5).

**While the code was written,** it was run on validation scenarios `val-000` and `val-001` and train scenario `train-000`:
- zero-fault identity;
- realized fault rates;
- run time;
- one demonstration episode.

These were code checks. No fault level, parameter or policy was chosen from their numbers. The parameters in §1–§4 are fixed here, not tuned.

## 1. Question

**RQ3:** do unreliable observations (late, missing, duplicated, reordered events) make unfairness worse?

**Measure:** the project's fairness criterion, the starvation rate at τ = 20 min (the share of trains with a waiting spell longer than 20 min; frozen definitions v1.1, the τ of the pre-registration).

**Comparison:** the same dispatcher with and without faults in what it observes. The trains move correctly either way: only the dispatcher's information is degraded.

## 2. Fault model (R9; `src/faults/`)

**What the dispatcher knows:**
- the timetable (routes, minimum stays, release times);
- the scenario's restrictions (planned);
- the clock;
- its own holds and commands in the current epoch;
- the messages it has received.

It gets **no acknowledgement** of a command: it learns that a train moved from the event message, as a CTC dispatcher learns from indications.

**Modelling note.** In this simulator every movement is either a commanded move or a timetabled exit. A dispatcher that trusted its own commands would therefore know the true state exactly, whatever the channel does. The `cmdlog` view shows this and is used only as a test (§5). The study models a dispatcher whose picture of the line comes from the message feed.

**Messages:**
- one **event message** per physical event (`enter`, `move`, `exit`), carrying:
  - the event time;
  - the train's new route position;
  - a per-train sequence number;
- a **position report** for every released train every 300 s of simulated time (at multiples of 300 s), carrying:
  - its status (not entered / position and arrival time / left the line and when);
  - its sequence number so far.

Messages are sent in time order.

**Fault factors** (seconds on the D5 clock):

| Factor | Effect |
|---|---|
| latency `L` | every message arrives `L` after it was sent |
| loss `p` | each message is dropped independently |
| reordering `q` | each message is independently held back by an extra 1–300 s (uniform), so later messages can overtake it |
| duplicates `d` | each message independently arrives a second time, 1–300 s after the first copy |

**E5 levels, one factor at a time** (requirements E5):

| Level | Factor | Value |
|---|---|---|
| `none` | — | — |
| `lat30`, `lat120` | latency | 30 s, 120 s |
| `loss5`, `loss10` | loss | 5%, 10% |
| `reord10`, `reord20` | reordering | 10%, 20% |
| `dup10` | duplicates | 10% |

**Channel seed:** a function of the scenario seed and the level, the same for every policy. The channel uses its own RNG, never the simulator's.

**What the faults affect:**
- **The guard always checks moves against the true state.** A command for a train that, in truth, is not ready at the position the view shows does nothing (a *stale command*). A command the true guard refuses is a *guard rejection*, and the train is held as in P1. Both are counted and reported as diagnostics. **Neither is a safety result** (R10).
- When the dispatcher has no train it believes movable, the epoch ends: every truly ready train is held (a `policy_hold` if it was truly feasible). This is how a stale view turns into waiting and starvation.

## 3. Observation modes

| Mode | The dispatcher sees |
|---|---|
| `oracle` | the true state (no wrapper) |
| `naive` | every received message taken as current, in arrival order: late, duplicated or overtaken messages can move a train backwards in the view, and a lost exit message leaves a phantom train until the next report |
| `estimator` (R10) | timetable dead reckoning: messages are applied only if newer than what is known (sequence numbers), so duplicates and overtaken messages are dropped; a train at its destination is taken off the line when its timetabled minimum stay ends; reports repair missed events |
| `cmdlog` | estimator plus its own commands taken as executed. **A test only:** it must equal the oracle trace under every fault level |

**Age features (R10)**, available to the age-aware policy:
- the age of the newest information about each train (event or report time; normalized by 600 s);
- a flag set when no message about a released train has been received for more than 360 s (a report went missing).

## 4. Policies

All three existing policies are frozen, with no retraining or tuning.

- **FCFS** (`entry_time` tie-break): the G0 base policy.
- **R7 heuristic**, τ = 20 min, weights 0:1:0: the G1 choice for τ = 20.
- **Fairness RL v2** `v2_fair_l0.25_t20`, seeds 0–2: the P5b method, liveness mask 600 s.
- **Age-aware RL (new, R10)** `p6_age_l0.25_t20`, seeds 0, 1, 2:
  - **Same as v2:** the network, PPO hyperparameters and 1M-step budget are the frozen P3 values; the reward is R8 with λ = 0.25 and τ = 20 min; liveness mask 600 s. Only the features and the training environment change.
  - **Features:** v2's fairness features plus the two age features, computed on the estimator view.
  - **Training environment:** the faulty-observation env (`src/envs/fault_env.py`). Each episode draws its E5 level uniformly from the 8 levels and its channel seed from the env RNG. The reward comes from the true simulator.
  - **Warm start:** behaviour cloning on demonstrations from a *privileged FCFS teacher* (`src/faults/teacher.py`).
    - The teacher moves, among the trains the view shows as movable, the one that truly is movable and that FCFS would pick on the true state.
    - If no such train exists, it ends the epoch.
    - With no faults it is exactly FCFS.
    - Demonstrations: 40 train scenarios × 8 levels, every 16th step kept.
    - Same BC settings and critic regression as P5b.
  - **Checkpoint selection:** the warm-started model is the timestep-0 checkpoint. Checkpoints are compared every 200k steps by the mean validation objective J on the 20 validation scenarios. Scenario *k* runs at level `VAL_LEVELS[k mod 8]`, in the order of §2, with its fixed channel seed. Validation is used for nothing else.

## 5. E5 runs (single test evaluation, logged)

**The 40 test scenarios run once,** logged in `results/p6/test_access_log.csv` with the SHA-256 of this file.

| Policy | Arms |
|---|---|
| FCFS, R7, RL v2 | `oracle`; `naive` at all 8 levels; `estimator` at the 7 non-zero levels |
| Age-aware RL | `estimator` at all 8 levels |

That makes 56 arms (104 policy-seed members) and 4,160 runs. RL arms average their 3 seeds within a scenario, as in P5.

**Checks** (`results/p6/checks.json`; unit tests in `tests/test_faults_p6.py`):
1. **Zero faults:** every `naive|none` test run has the same trace (SHA-256) as its `oracle` run, for FCFS, R7 and RL v2 (200 runs). Unit tests also cover the estimator view and MDF.
2. **Fixed actions:** under a fixed command sequence, the true trajectory is identical with and without the wrapper at every fault level (unit test). `cmdlog` equals the oracle under faults (unit test).
3. **Realized fault rates,** pooled over the runs of a level:
   - loss, reordering and duplicates within 0.5 percentage points of the configured value;
   - latency exact (no message delivered at any other delay).

   Out-of-order delivery is reported.
4. **One factor per level** (by construction; tested).
5. **Estimator error against ground truth:** at every decision epoch, the share of released trains whose believed position or finished status differs from the truth (`belief_error_rate`), per arm.
6. **Rejections:** stale commands and guard rejections, reported per arm, separately from any fairness or delay result.
7. **Checker:** every trace goes through the independent checker.

## 6. Statistics and the RQ3 verdict

**Statistics,** as P5 (protocol §6):
- paired at scenario level;
- bootstrap 95% CIs (B = 20,000, seed 20261204);
- Wilcoxon signed-rank;
- Holm within a family.

**Primary family** (12 tests): for each of FCFS, R7 and RL v2, and each fault type at its highest level (`lat120`, `loss10`, `reord20`, `dup10`), compare `naive` with `oracle` on the starvation rate at τ = 20 min.

**A harmful increase:** Holm p < 0.05, the mean difference > 0, and a relative increase of at least **10%** (half the 20% size the Stage 1 target required for an improvement).

**Verdict on RQ3:**
- **Supported:** for at least one fault type, at least two of the three policies show a harmful increase.
- **Partly supported:** at least one significant increase (any size), but not the above.
- **Not supported:** no significant increase.

Significant *decreases* are reported too.

**Secondary family** (mitigation, 34 tests, Holm; starvation at τ = 20 min and total delay with the 2 h D8 penalty):
- estimator vs naive, at the highest level of each fault type, for FCFS, R7 and RL v2 (24 tests);
- age-aware RL vs estimator + RL v2, at the highest level of each fault type (8 tests);
- age-aware RL without faults vs RL v2 oracle (2 tests).

**Descriptive** (`dose_response.csv`, figure): every arm against its own policy's oracle on:
- starvation at 20 and 30 min;
- total delay;
- mean, p95 and Gini of `d_i`;
- worst decile;
- max consecutive denials;
- completion.

The age-aware RL's reference is its own `none` level.

**Whether a fault hurts fairness beyond delay** is read from these: Gini and the worst decile, and the relative change in starvation against the relative change in mean delay. This reading is descriptive.

## 7. Not claimed

- **No safety result:** guard rejections show the guard working, not the policy being safe.
- **The fault values are the E5 grid,** not measurements of a real system. The 300 s report period and the 1–300 s extra delay are modelling choices, fixed here.
- **One corridor** (Konkan), synthetic disruptions, simulation only.

## 8. Commands

| Step | Command |
|---|---|
| Demonstrations | `python -m experiments.p6_demos 3` → `results/p6/rl/demos_age.npz` |
| Trainings | `RL_DIR=results/p6/rl bash experiments/p5_queue.sh results/p6/rl/jobs_p6.txt 3` |
| E5 test | `python -m experiments.p6 test 3` |
| Analysis | `python -m experiments.p6 analysis` |
| All of it | `bash experiments/p6_run.sh 3` |
