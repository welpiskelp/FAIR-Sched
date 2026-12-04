# Shared env and baselines (P3: R4)

*Simulation, synthetic. Written 2026-12-04. Records decision **D7** and the proposed **D8**. Fixes the PPO budget that P5 reuses.*

| Part | Code | Output |
|---|---|---|
| Live delay, notebook J, timing | `src/baselines/common.py` | — |
| FCFS ×3, MDF | `src/baselines/heuristics.py` | — |
| Khadilkar RL (port) | `src/baselines/khadilkar/` | `results/p3/khadilkar/` |
| Gymnasium env | `src/envs/rail_env.py` | — |
| Delay-only PPO | `src/baselines/ppo_config.py`, `experiments/p3_train_ppo.py` | `results/p3/ppo/seed{0,1,2}/` |
| Notebook replication | `experiments/p3_khadilkar_replication.py` | `results/p3/khadilkar_replication/` |
| All baselines × all scenarios | `experiments/p3_baselines.py` | `results/p3/` (`runs.csv`, `policy_summary.csv`, `train_metrics.csv`, `run_manifest.json`, `test_access_log.csv`); traces in `results/runs/p3/` (not tracked) |
| Tests | `tests/test_baselines.py` | — |

## 1. Shared pipeline

Every baseline runs through the same pieces:
- the P2 scenario files;
- the study simulator configuration `STUDY_SIM_CONFIG`: slot reservation plus the gridlock check (D4 as revised in P2), headway 60 s, hold step 60 s;
- the same guard, and the independent checker on every trace;
- the frozen metric functions (definitions v1.1).

Each scenario's own seed is the simulator seed for every policy. That makes the design paired (`run_manifest.json`).

The **live delay** of a train (`DelayTracker`) is the delay accrued so far under the frozen definition. At the end of a run it equals `D_i` from `src/fairness/metrics.py` (tested). MDF ranks trains by it, the PPO reward is built from it, and it is one of the env's features.

## 2. Heuristics and decision D7

Both heuristics are **central, work-conserving dispatchers**. While any ready train is guard-feasible, one of them is moved. They differ only in which goes first. Priority is not used, because all trains have priority 1.

| Policy | Order |
|---|---|
| FCFS | The train ready longest at its current position goes first: the smallest `ready_since`, or the release time for a train not yet on the line. |
| MDF | The largest live delay goes first. Fixed tie-break: FCFS order, then train ID. |

**D7: FCFS tie-breaks**, fixed before any run (the proposed default):

| Variant | Tie among trains with the same `ready_since` |
|---|---|
| `fcfs_train_id` | Lower train ID first. |
| `fcfs_entry_time` | Earlier origin release time first, then train ID. |
| `fcfs_random` | Seeded random, with the policy seed set to the scenario seed, so runs replay and stay paired. |

## 3. Khadilkar RL (port of the notebook)

**Ported unchanged** from `baselines/Tracktion_RL.ipynb`:
- `CFG`;
- `choose_action`, the modified ε-greedy of Fig. 4;
- `deadlock_avoidance_prior`, the notebook's Table I reconstruction;
- `QTable`: success-rate Q-values, neighbour smoothing and prior pseudo-counts;
- the training loop: ε decay to 0.05 over 80% of the episodes, and the goal-programming success test with ρ = 0.25.

**Removed:** `ensure_data()`. Data comes from `data/` through `src.data`.

**Replaced:** the notebook's own `RailSim` is replaced by the shared simulator, guard and decision interface.
- The agent answers MOVE or HOLD for each ready train in critical-first order. A rejected MOVE is penalised in the Q-table, and the train is held, as in the notebook.
- Line entry needs no decision. A released train enters when the guard allows, as in the notebook.
- The state is the notebook's: the statuses `S_r` of the resources from 2 behind to 6 ahead, plus priority. It is built from occupied, headway-blocked and reserved tracks, split by direction. To count headway-blocked tracks by direction, the simulator now records the direction of the train that released each track (`released_dir`). This is state only and changes no trace.

**Adapted for the study scenarios** (a P3 deviation). The notebook marks a state's MOVE as infeasible for good whenever a move from that state is rejected (`penalise_infeasible`). That assumes the rejection is a property of the state. The study scenarios add causes the notebook never had and its state does not encode:
- temporary section closures;
- station capacity reductions;
- the gridlock check.

The first study training applied the notebook's rule unchanged, and it failed:
- **All 900 training episodes, over 3 seeds, ended at the 72 h horizon.**
- **Every selected Q-table completed 0 of 20 validation runs.**

The cause was traced in one episode. Six closure rejections and a few `no_slot_beyond` rejections taken under a closure flagged ordinary congested states. A flagged state always halts, even when exploring. So once a closure lifted, the trains queued behind it never moved again: 10 trains stuck, 414k holds and 14 moves in the trained policy. Prior-only and untrained exploring runs of the same scenario complete in about 47 h.

The fix: a rejection with reason `closed` or `gridlock`, or one with a restriction active on the next two resources, is not penalised, and the train is still held as before. Rejections the notebook's state represents are penalised as in the notebook (tested). With no restrictions and no gridlock firings, behaviour is unchanged. So the P1-rule replication is identical, and only the study-configuration (0.9, 0.9) rows moved slightly (see the rerun note above).

The failed run is kept in `results/p3/khadilkar/superseded_v0/` (curves and selection). Its Q-tables are under `results/runs/`, untracked.

The validation selection rule was also fixed. With every run unfinished, the mean J was infinite for both settings, and a plain mean-J rule silently kept the first. The rule is now: the most completed validation runs, then the lowest mean J over the completed runs.

**Notebook replication** (the plan's P3 check; D3: the 10 perturbed Konkan timetables, replication use only). The protocol is the notebook's: train 300 episodes on the base timetable, freeze the Q-table, and evaluate on the 10 perturbed timetables with simulator seeds 100+k.

Results (`results/p3/khadilkar_replication/replication.csv`; mean J in minutes over the 10 perturbed timetables, with 0/10 deadlocks in every row):

| Method | Notebook | Port, P1 rule (the notebook's setting), seeds 0 / 1 / 2 | Port, study configuration, seeds 0 / 1 / 2 |
|---|---|---|---|
| Greedy, critical-first | 27.47 | 27.47 | 27.47 |
| Prior only, no learning | 27.47 | 27.47 | 27.47 |
| Trained 300 episodes, α=0.9, τ=0.9 | 27.93 | 27.86 / 27.82 / 28.22 | 27.54 / 28.00 / 28.22 |
| Trained 300 episodes, α=1.0, τ=0.6 | 27.59 | 27.47 / 27.47 / 27.47 | 27.47 / 27.47 / 27.47 |

**The port reproduces the notebook:** 0/10 deadlocks with reservation. Greedy and prior-only match exactly. The trained Q-table is within ±0.37 min of the notebook's value at (0.9, 0.9). **The notebook's finding also reproduces: RL ≈ greedy.** Learning does not beat move-whenever-feasible. With (0.9, 0.9) it is 0.07–0.75 min worse, and with (1.0, 0.6) it equals greedy.

The difference at (1.0, 0.6), 27.47 here against 27.59 in the notebook, has a likely explanation, which was not tested separately:
- With α = 1 and τ = 0.6 the policy moves whenever the two Q-values are close or moving is preferred. It halts only where halting is clearly preferred, which in practice is where the move is infeasible anyway. So it behaves as greedy, which is the notebook's own explanation.
- In the notebook, the Q-table is trained in the notebook's simulator, which differs from ours in detail. The notebook declares a stall after 180 min and has a separate head-on deadlock test, and its event loop processes trains one by one. A few states there probably keep a clear halt preference, costing 0.12 min. In our runs none do, because the result equals greedy exactly.

The gridlock check never triggers for the greedy drivers on these timetables (P2), so the study configuration gives the same greedy and prior-only numbers. The trained (0.9, 0.9) rows differ slightly. Exploring training episodes do reach states where the gridlock check fires, and those rejections are not penalised after the adaptation below.

*Rerun after the adaptation.* The P1-rule rows are identical to the first run. Under the study configuration, the (0.9, 0.9) rows changed from 27.69 / 27.90 / 28.30 to 27.54 / 28.00 / 28.22. The (1.0, 0.6) rows are unchanged. The superseded table is kept in the scratch log only. The conclusion (RL ≈ greedy, 0/10 deadlocks) is unchanged.

**Study training.** 300 episodes on the **train split** (the 40 train scenarios in turn), on the study configuration, for seeds 0, 1 and 2. The test-time (α, τ) was chosen per seed **on the validation split**, between the notebook's two settings (0.9, 0.9) and (1.0, 0.6). The rule is the most completed runs first, then the lowest mean notebook J over the completed runs (`selection.csv`, `selection_val_runs.csv`, `selected.json`).

Results (`results/p3/khadilkar/`). Training episodes all completed: 900 of 900. The goal-programming successes were 214, 179 and 177 of 300 for seeds 0, 1 and 2.

Validation selection, completed runs out of 20 and mean notebook J over the completed runs:

| Seed | (0.9, 0.9) | (1.0, 0.6) | Selected |
|---|---|---|---|
| 0 | 20/20, 77.53 min | 20/20, 70.98 min | (1.0, 0.6) |
| 1 | 20/20, 78.97 min | 20/20, 71.17 min | (1.0, 0.6) |
| 2 | 19/20, 83.32 min | 20/20, 70.91 min | (1.0, 0.6) |

All three seeds select the notebook's aggressive setting (1.0, 0.6), which on the perturbed timetables behaves like greedy. One seed's (0.9, 0.9) policy leaves one validation run at the horizon. J here is on the scenarios, so it is not comparable with the 27.47 on the perturbed timetables.

## 4. Gymnasium env

`RailDispatchEnv` is a central-dispatcher env over the P1 decision interface. P5 reuses it.

- **Actions:** `Discrete(82)`. Actions 0–80 move that train. Action 81 ends the decision epoch, holding every remaining ready train.
- **Mask:** exactly the guard-feasible ready trains, plus end-epoch, which is always allowed. The agent can therefore only propose moves the guard accepts, and it can still hold feasible trains (a D6 denial). Tested: on 120+ sampled states the mask equals the set a separate `Guard.check` accepts.
- **Auto-advance:** while no ready train is feasible, the env ends epochs itself. The agent is asked only when it has a choice.
- **Observation:** 12 `base` features per train plus 4 global features, giving 976 values. The `fairness` set adds the current waiting spell, the denials in that spell and the total waiting so far (R8, P5), giving 1,219 values.
- **Reward:** pluggable. `DelayReward` (delay-only) is minus the live delay accrued by all trains since the last step, in hours, plus the D8 penalty for each unfinished train at a deadlock or horizon stop. Tested: over an episode the rewards sum to minus the total delay.
- **Checks:** `gymnasium.utils.env_checker.check_env` passes for both feature sets. A masked action sent anyway (only possible without masking) is treated as end-epoch and counted in `info`.

## 5. Delay-only PPO (frozen budget)

`src/baselines/ppo_config.py` fixes the values below now, because P5 reuses them unchanged.

| Setting | Value |
|---|---|
| Algorithm | MaskablePPO (sb3-contrib 2.9.2), `MlpPolicy` |
| Network | [256, 256], separate actor and critic |
| Budget | **1,000,000 timesteps per seed**, seeds 0, 1, 2 |
| Rollouts | 4 parallel envs × 1,024 steps, batch 256, 10 epochs |
| Optimiser | lr 3e-4, γ 0.995, GAE λ 0.95, clip 0.2, entropy 0.01 |
| Training data | Train split only. Each episode draws a random train scenario. |
| Model selection | Every 200k steps, a deterministic run on the **validation split**. The checkpoint with the lowest mean total delay (D8 penalty included) is kept. |

Training curves are in `monitor.*.csv` (episode return and length) and the validation curves in `eval.csv`.

**Training results** (`results/p3/ppo/seed{k}/eval.csv`). Deterministic validation runs, all 20 validation scenarios. The second figure in each cell is the selection metric, the mean total delay per run in hours, D8 penalty of 2 h per unfinished train included:

| Timesteps | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 200k | 0/20 completed, 6,667 h | 18/20, 665 h | 20/20, 262 h |
| 400k | 20/20, 165 h | 17/20, 784 h | 0/20, 945 h |
| 600k | **20/20, 142 h** | **17/20, 662 h** | **20/20, 160 h** |
| 800k | 15/20, 1,163 h | 14/20, 1,396 h | 5/20, 4,524 h |
| 1M | 6/20, 2,613 h | 12/20, 1,250 h | 9/20, 2,912 h |
| final (1,003,520) | 1/20, 2,902 h | 16/20, 794 h | 8/20, 3,064 h |

**Selected:** the 600k checkpoint for all three seeds (in bold).

**Training is unstable.** Every seed peaks around 600k steps and then degrades sharply: at 1M only 6–12 of 20 validation runs complete. Within the frozen budget, early stopping on validation is what makes PPO usable. Seed 1's selected model still leaves 3 validation runs unfinished. As the plan's risk table requires, this is reported, not tuned away. The budget stays frozen for P5, so fairness-aware PPO gets the same 1M steps with the same validation selection. Training curves: `results/p3/training_curves.png`. The training return, from stochastic actions on the train split, keeps rising to about 800k steps while deterministic validation degrades. So late training over-fits the train scenarios or the stochastic policy, and validation selection is needed.

## 6. Decision D8 (proposed): unfinished trains

A train that has not finished when a run stops keeps the delay it accrued up to the stop, plus a **fixed penalty of 2 h per unfinished train**. The sensitivity analysis uses **0 h and 4 h**. The PPO reward uses the 2 h value. The stored per-train metrics carry `censored` and **no** penalty, so P4 can apply all three values. The value is final only when written into `docs/preregistration.md` in P4.

## 7. Baseline runs (all policies × all 100 scenarios)

Run on 2026-12-04 after the P4 pre-registration commit (`055ebd7`). `results/p3/policy_summary.csv` and `runs.csv`: 10 policies × 100 scenarios = 1,000 runs, 3 workers.

| Policy | Runs completed (test / train / val) | Unfinished trains (all runs) | Train completion | Deadlocks | Checker failures | Decision time (ms per call) |
|---|---|---|---|---|---|---|
| `fcfs_train_id` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.057 |
| `fcfs_entry_time` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.062 |
| `fcfs_random` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.067 |
| `mdf` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.069 |
| `khadilkar_rl_s0` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.39 |
| `khadilkar_rl_s1` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.34 |
| `khadilkar_rl_s2` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.33 |
| `ppo_s0` | 40 / 40 / 20 | 0 | 100% | 0 | 0 | 0.80 |
| `ppo_s1` | **34 / 34 / 17** | 789 | 90.3% | 0 | 0 | 0.96 |
| `ppo_s2` | 39 / **37** / 20 | 261 | 96.8% | 0 | 0 | 0.80 |

**Observations:**
- **Every trace passes the independent checker.** `run_manifest.json` confirms that every policy ran on the same scenario and seed list (`identical_for_every_policy: true`).
- **No policy deadlocks.** This is the D4 revision at work. Every unfinished run is a **horizon** stop by PPO: its deterministic policy keeps ending epochs without moving feasible trains, which counts as a denial, not a deadlock.
- Pooled over its three seeds, **PPO completes 95.7% of trains on the test split** (417 of 9,720 unfinished). That is just above the pre-registered 95% eligibility bar (`docs/preregistration.md` §5).
- Khadilkar has about 11,200 rejected MOVEs per 100 runs. These are guard rejections of the agent's proposals, so the train is held. They are reported as a diagnostic, not as unsafe moves, because no rejected move is ever committed.
- **Decision time** is the policy's own time per call. The central dispatchers make one call per epoch. Khadilkar makes one call per epoch and answers several trains in it. PPO is one network forward pass per action, on CPU with 1 thread.

As the plan requires, **no bias analysis was run** and no delay or fairness summary was computed. P3 records only completion, deadlocks, checker results and decision runtime. The per-train metric rows are stored for P4. The test scenarios were run once, with frozen and already selected policies, and the access is logged in `test_access_log.csv`.
