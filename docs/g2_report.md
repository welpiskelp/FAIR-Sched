# G2 report: observation faults (P6: R9, R10, E5), RQ3 verdict

*Simulation, synthetic. Konkan-derived scenarios with synthetic disruptions. 2026-12-06. Protocol: `docs/p6_protocol.md` (commit `e69dd62`, before any training or test run). Results: `results/p6/`. Figure: `results/p6/e5_dose_response.png`.*

## Verdict

**RQ3, "Do unreliable observations make unfairness worse?": partly supported.**

**What raised starvation.** Late, lost and reordered messages raise starvation (waiting spells over 20 min) significantly, but only slightly:

| Fault | Policies with a significant rise | Rise |
|---|---|---|
| Latency 120 s | all three | +5% to +8% |
| Loss 10% | RL v2 | +5% |
| Reordering 20% | FCFS and RL v2 | +3% to +4% |
| Duplicates | none | — |

**Why not "supported":** no increase reaches the pre-registered 10% harm size, which needed two of the three policies under one fault type.

**What faults mostly do is make everyone later, not the starving trains worse off:**
- **Delay grows much faster than starvation:**
  - at 120 s latency, total delay is +52% against +5% to +8% starvation;
  - at 20% reordering, +14% to +16% against +3% to +4%.
- **Delay inequality falls:** the Gini of `d_i` drops at every fault level, by 23% at 120 s latency.
- **The worst-off trains' delay rises less than average delay** (worst decile vs mean `d_i`).

**Mitigation:**
- **The R10 estimator** fully removes the effect of duplicates and halves the view error under reordering. It cannot help with latency or loss, which leave it nothing to recover from.
- **The new age-aware RL failed.** With no faults it equals the RL v2. Under 120 s latency it starves 21% more trains than the RL v2 with the estimator, at 2.4× the delay.

## 1. What was run

**Fault model** (protocol §2):
- The dispatcher learns about the line only from messages: one per movement, plus a position report for every train every 300 s.
- The trains always move correctly, and the guard always checks moves against the true state.
- E5 varies one fault at a time:

| Fault | Levels |
|---|---|
| Latency | 30 s, 120 s |
| Loss | 5%, 10% |
| Reordering | 10%, 20% |
| Duplicates | 10% |

**Policies** (all frozen except the new model):
- FCFS (`entry_time`);
- R7 heuristic (τ = 20 min, 0:1:0);
- fairness RL v2 (P5b, 3 seeds);
- **age-aware RL (new, 3 seeds):** trained on the faulty env, with the information age and missing-report flag as extra inputs, warm-started from a privileged FCFS teacher.

**Views:**
- **naive:** trusts each message as it arrives;
- **estimator (R10):** sequence numbers plus timetabled exits;
- **oracle:** the true state.

**Scale:** 56 arms, 4,160 test runs on the 40 test scenarios.

**Provenance:**
- The test run happened once, logged in `results/p6/test_access_log.csv`. The protocol hash there equals the committed file.
- The run metadata marks the tree "dirty" only because of untracked result files. `git diff` against `e69dd62` is empty for all code.

**Age-aware RL training:**
- 320 demonstration episodes (40 train scenarios × 8 levels), all completed; 119,359 samples.
- 3 trainings of about 1 h 45 min each.

## 2. Checks (protocol §5; `results/p6/checks.json`)

| Check | Result |
|---|---|
| Zero faults: `naive \| none` trace = oracle trace (SHA-256) | **200 / 200 identical** (FCFS 40, R7 40, RL v2 120) |
| Fixed commands give the same trajectory under faults; `cmdlog` view = oracle | unit tests pass (`tests/test_faults_p6.py`) |
| Realized rates, pooled per level (tolerance ±0.5 pts; latency exact) | all within; see below |
| One factor per level | yes |
| Checker | 0 failures in 4,160 runs |
| Deadlocks | 0 |
| Horizon runs | 4, all age-aware RL (loss 10%: 3; reordering 20%: 1) |

**Realized fault rates** (`fault_rates.csv`):

| Fault | Configured | Realized |
|---|---|---|
| Loss | 5.0%, 10.0% | 4.99%, 9.996% |
| Reordering | 10%, 20% | 10.01%, 19.97% (messages overtaken: 9.8%, 19.5%) |
| Duplicates | 10% | 10.01% |
| Latency | 30 s, 120 s | every message arrived at exactly the configured delay |

## 3. Primary result: naive view at each fault's highest level vs the oracle

Starvation rate at τ = 20 min; Holm over the 12 tests (`comparisons.csv`):

| Policy | Latency 120 s | Loss 10% | Reordering 20% | Duplicates 10% |
|---|---|---|---|---|
| FCFS (oracle 0.513) | **0.553 (+7.8%, p = 0.004)** | 0.535 (+4.5%, p = 0.10) | **0.535 (+4.3%, p = 0.025)** | 0.521 (+1.6%, n.s.) |
| R7 heuristic (0.515) | **0.553 (+7.4%, p = 0.003)** | 0.538 (+4.5%, p = 0.10) | 0.534 (+3.8%, p = 0.053) | 0.518 (+0.7%, n.s.) |
| Fairness RL v2 (0.546) | **0.575 (+5.4%, p = 0.002)** | **0.571 (+4.6%, p = 0.002)** | **0.561 (+2.8%, p = 0.047)** | 0.545 (−0.1%, n.s.) |

**Six of 12 comparisons are significant increases;** bold marks a significant increase. None reaches +10%, so no fault type meets the "supported" condition.

## 4. Faults raise delay much more than unfairness

FCFS with the naive view, as a ratio to the oracle (`dose_response.csv`); the R7 heuristic and RL v2 look the same:

| Level | Starvation (20 min) | Starvation (30 min) | Total delay | Mean `d_i` | Worst decile `d_i` | Gini `d_i` |
|---|---|---|---|---|---|---|
| Latency 30 s | 0.96 | 0.96 | **1.16** | 1.07 | 0.96 | **0.89** |
| Latency 120 s | 1.08 | 1.07 | **1.53** | 1.47 | 1.24 | **0.77** |
| Loss 5% | 1.02 | 1.03 | 1.05 | 1.03 | 0.98 | 0.96 |
| Loss 10% | 1.05 | 1.09 | **1.12** | 1.12 | 1.07 | 0.95 |
| Reordering 10% | 1.01 | 1.05 | 1.08 | 1.06 | 1.01 | 0.94 |
| Reordering 20% | 1.04 | 1.06 | **1.16** | 1.16 | 1.11 | 0.93 |
| Duplicates 10% | 1.02 | 1.02 | 1.03 | 1.02 | 1.01 | 0.99 |

**How to read it:**
- **A stale view mostly slows the whole line.** The dispatcher sends commands for trains that have already moved (5,193 stale commands per run at 120 s latency) and misses trains that have become free. Every train loses time, so absolute delay rises while delay inequality falls.
- **At 30 s latency, starvation even falls a little:** −4% for FCFS (p = 0.055) and −3% for RL v2 (p = 0.05), while delay rises 16%.
- **Starvation rises only when the view is badly wrong for minutes at a time:** 120 s latency, 10% loss, or 20% reordering.
- **The R7 heuristic gives no protection.** At 120 s latency its trace is identical to FCFS's in 35 of 40 scenarios. Its denial counter is built from the dispatcher's own (stale) view.

## 5. Mitigation (secondary family, Holm over 34 tests; `mitigation.csv`)

### Estimator (R10) vs naive view

**Share of released trains placed wrongly in the view** (`belief_error_rate`), naive → estimator:

| Fault | Naive | Estimator |
|---|---|---|
| Duplicates 10% | 0.68% | **0** |
| Reordering 20% | 2.0% | 1.16% |
| Loss 10% | 1.18% | 1.16% |
| Latency 120 s | 4.07% | 4.05% |

**What that buys:**
- **Duplicates:** the estimator recovers the oracle exactly. FCFS total delay is −2.7% against the naive view (Holm p < 0.001), and the age-aware RL's duplicates level is identical to its no-fault level.
- **Reordering:** total delay −3.4% (FCFS) and −2.6% (R7), not significant after Holm. Starvation −2% to −3%, not significant.
- **Latency and loss:** no difference. A late or missing message carries nothing the timetable can predict, because in this simulator trains move only when commanded.

**The deeper limit is the information model.** A dispatcher that trusted its own commands (`cmdlog`) would know the true state exactly under every fault, as the unit test confirms. The faults matter only because the study models a dispatcher that learns about movements from the message feed (protocol §2).

### Age-aware RL (R10)

| Comparison | Starvation (20 min) | Total delay |
|---|---|---|
| no faults vs RL v2 oracle | 0.541 vs 0.546 (n.s.) | 126.5 h vs 126.8 h (n.s.) |
| vs estimator + RL v2, latency 120 s | **0.693 vs 0.575 (+21%, p < 0.001)** | **2.39× (p < 0.001)** |
| vs estimator + RL v2, loss 10% | 0.579 vs 0.569 (n.s.) | **1.91× (p < 0.001)** |
| vs estimator + RL v2, reordering 20% | 0.558 vs 0.562 (n.s.) | 1.32× (n.s.) |
| vs estimator + RL v2, duplicates 10% | 0.541 vs 0.546 (n.s.) | 1.00 (n.s.) |

**Why it failed:**
- **As in P5b, PPO never improved on the warm start.** For all 3 seeds the selected checkpoint is timestep 0. Later checkpoints finished only 2–8 of the 20 validation runs.
- **The warm start itself is weak.** Its imitation of the privileged teacher reaches 66% accuracy (P5b's FCFS imitation: 90%). The teacher's choices depend on the true state, which the student cannot see.
- **It is worst exactly where the faults are strongest:** at 120 s latency it holds trains it should move. It produced the only 4 unfinished runs: 51–68 trains unfinished, loss 10% and reordering 20%.

**The age features did not turn into a better policy** under this training budget.

## 6. Diagnostics (not safety results)

| Arm | Stale commands per run | Guard rejections per run |
|---|---|---|
| FCFS, latency 120 s | 5,193 | 122 |
| FCFS, loss 10% | 1,346 | 59 |
| FCFS, reordering 20% (naive) | 2,259 | 111 |

- **Stale command:** sent for a train that was not where the view showed it.
- **Guard rejection:** refused by the true guard.

The guard refused every unsafe proposal, so the checker found no violations. This shows the guard working. **It is not a safety claim for any policy** (R10).

## 7. Deviations and limits

**Deviation:**
- **Run metadata "dirty" flag:** set by the untracked result files present during the run. The code was unchanged from `e69dd62`.

**Limits:**
- **The fault values are the E5 grid,** not measured from a real system. So are the 300 s report period and the 1–300 s extra delay, fixed in the protocol.
- **The results depend on the information model:** no command acknowledgements, as in a dispatcher that learns about movements only through indications.
- **One corridor,** synthetic disruptions, simulation only.
- **The age-aware RL had one budget** (the frozen P3 PPO settings). A different budget or a better teacher was not tried.

## 8. Recommendation

**P6 is complete.** With RQ1 (G0: pass), RQ2 (G1: not supported in substance) and RQ3 (G2: partly supported), the study's three research questions all have verdicts.

**Options:**
1. **(a) Approve G2 and freeze P0–P6** (tag the code, lock the result files), then write up.
2. **(b) Approve G2 and start P7.** The streaming pipeline and results UI make no new research claims.
3. **(c) Stop here.**

**Recommended: (a).** P7 is engineering and optional for the research claims.
