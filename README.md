# FAIR-Rail

Do dispatch policies starve individual trains on a single-track corridor, and can that be reduced?

A simulation study on the Konkan corridor. It is **not** a real signalling or control system. All scenarios and results are labelled "simulation, synthetic".

## Status

| Phase | Content | State |
|---|---|---|
| P0 | Repo setup, data validation, decisions D1–D3 | Done |
| P1 | Simulator, guard, checker (E1), decisions D4–D5 | Done |
| P2 | Metric definitions (v1.1, D6), `F_i`, CP-SAT reference schedule, scenarios, D4 revised (gridlock check) | Done |
| P3 | Gymnasium env, FCFS ×3 (D7), MDF, Khadilkar RL port, delay-only PPO, all on all 100 scenarios | Done |
| P4 | Pre-registration (D8, D9), bias analysis, gate G0 | Done: G0 passed |
| P5 | R7 fairness heuristic, R8 fairness-aware RL, E3 sweep, E4 ablations, gate G1 | G1 report written (RQ2: partly supported by rule, not in substance); P5b addendum, RL v2 (liveness mask + FCFS warm start): not supported. Approved (owner moved on to P6, 2026-12-06) |
| P6 | R9 fault wrapper, R10 estimator and age-aware RL, E5 sweeps, gate G2 | G2 report written (RQ3: partly supported; increases significant but below 10%). Approved 2026-12-06; P0–P6 frozen at tag `p0-p6-frozen` |
| P7 | R11 Kafka streaming pipeline, R12 results UI, E6 checks (no research claims) | Done: E6 passes (streamed = in-process at every fault level); awaiting approval |

## Setup

**Full step-by-step instructions** (installing the dependencies, checking the install, viewing results, re-running each phase, troubleshooting): [`instructions.md`](instructions.md). The complete project report is [`docs/FAIR-Rail_Project_Report.pdf`](docs/FAIR-Rail_Project_Report.pdf).

Python ≥ 3.11 (developed on 3.13).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # Linux / macOS
```

`requirements.txt` pins the direct dependencies, and `requirements-lock.txt` holds the full resolved set. P0 itself needs only the standard library.

## Commands

Run everything from the repo root.

```bash
python -m pytest                              # the whole test suite (add --basetemp=<dir> if the default temp dir is not writable)
python -m experiments.p0_data_validation      # P0 data analysis -> results/p0/
python -m experiments.p1_e1_reservation       # P1 reservation on/off replication -> results/p1/
python -m experiments.p2_free_flow            # P2 F_i table and single-train check -> results/p2/
python -m experiments.p2_scenarios            # P2 scenario set, split manifest, simulator check -> results/p2/
python -m experiments.p2_deadlock_avoidance   # P2 D4 revision: P1 rule vs reservation + gridlock check -> results/p2/
python -m experiments.p2_reference_schedule   # P2 CP-SAT reference schedule (~15 min) -> results/p2/reference/
python -m experiments.p3_khadilkar_replication  # P3 notebook replication on the 10 perturbed timetables
python -m experiments.p3_train_khadilkar      # P3 Khadilkar Q-tables (train split), (alpha, tau) on validation
python -m experiments.p3_train_ppo 0          # P3 delay-only PPO, one seed (0, 1, 2; ~1-2 h each)
python -m experiments.p3_training_curves      # P3 training-curve figure
python -m experiments.p3_baselines 3          # P3 all baselines x all scenarios (workers) -> results/p3/
python -m experiments.p4_sensitivity_runs 3   # P4 D2 rule (b) and reservation-off reruns (heuristics, test)
python -m experiments.p4_bias_analysis 3      # P4 pre-registered analysis and G0 -> results/p4/
python -m experiments.p5_reward_refs          # P5 R8 normalization references (train split)
python -m experiments.p5_heuristic_sweep 2    # P5 R7 sweep on validation
bash experiments/p5_queue.sh results/p5/rl/jobs_sweep.txt 2   # P5 R8 trainings (~50 min each; uses .venv python)
python -m experiments.p5_select heuristic     # P5 choose R7 settings on validation
python -m experiments.p5_select rl 2          # P5 run the RL sweep on validation, choose lambda
python -m experiments.p5_test_eval 3          # P5 single test evaluation of the final configurations
python -m experiments.p5_analysis             # P5 statistics, target, RQ2 verdict, Pareto figures -> results/p5/
bash experiments/p5b_run.sh 3                 # P5b end to end: demos must exist (python -m experiments.p5b_demos), trainings, selection, test, analysis -> results/p5b/
bash experiments/p6_run.sh 3                  # P6 end to end: demos, age-aware RL trainings, single E5 test run, RQ3 analysis -> results/p6/
docker compose -f docker/kafka-compose.yml up -d   # P7 Kafka broker (Docker Desktop running; 127.0.0.1:9092)
python -m experiments.p7_stream all 3        # P7 E6: streamed vs in-process, replay, load test (validation only) -> results/p7/
python -m experiments.p7_stream demo         # P7: a few streamed runs so the UI's live panel shows traffic (writes no results)
streamlit run ui/app.py                       # P7 results UI (read-only over stored files)
python experiments/build_figure_report.py --execute  # all report/paper figures (notebooks/report_figures.ipynb -> docs/figures/) and docs/FAIR-Rail_Illustrated_Report.pdf; needs requirements-report.txt
```

## Layout

```text
data/Konkan/        input data (read-only, never modified)
data/...            other corridors: test fixtures only
baselines/          Tracktion_RL.ipynb (Khadilkar 2018 replication, source for the P3 port)
src/data/           loader, itineraries, conflict counter, scenarios   (P0, P2)
src/sim/            simulator, guard, reference drivers                 (P1)
src/checker/        independent trace checker (never imports src.sim)   (P1)
src/reference/      CP-SAT reference schedule (reference only)          (P2)
src/baselines/      FCFS, MDF, Khadilkar RL, delay-only PPO             (P3)
src/envs/           Gymnasium environment (P3); faulty-observation env  (P6)
src/fairness/       metrics (P2), fairness heuristic and RL             (P5)
src/faults/         fault channel, belief view / estimator, wrapper     (P6)
src/streaming/      Kafka pipeline: schema, fault stage, links           (P7)
src/ui/             read-only data layer of the results UI               (P7)
ui/                 Streamlit results UI                                 (P7)
docker/             single-node Kafka broker (compose file)              (P7)
src/utils/          run provenance and CSV/JSON logging
experiments/        analysis and experiment scripts
docs/               validation, definitions, pre-registration, gate reports
tests/              pytest suite
results/            result files, all tracked: results/p0–p7/, every run trace and per-train table (results/runs/), and every model checkpoint
```

## Documents

- [`docs/data_validation.md`](docs/data_validation.md): P0 findings, decisions D1 (exclusions), D2 (enforced run time) and D3 (use of the perturbed timetables), and the timetable conflict count.
- [`docs/simulator.md`](docs/simulator.md): simulator model, decision interface, guard and checker codes, trace schema, decisions D4 (reservation, plus the gridlock check added in P2; study runs use `STUDY_SIM_CONFIG`) and D5 (seconds).
- [`docs/e1_report.md`](docs/e1_report.md): E1 results and the reservation on/off replication.
- [`docs/definitions.md`](docs/definitions.md): frozen metric definitions (v1.1) including D6 (denial), `F_i`, the CP-SAT reference schedule, and the scenario generator and splits.
- [`docs/baselines.md`](docs/baselines.md): the shared env, the baselines, D7 (FCFS tie-breaks), the Khadilkar replication and adaptation, the frozen PPO budget, and the baseline run summary.
- [`docs/preregistration.md`](docs/preregistration.md): the pre-registered bias analysis and G0 rule, D8 and D9 (committed before the analysis).
- [`docs/g0_report.md`](docs/g0_report.md): the G0 gate report.
- [`docs/p5_protocol.md`](docs/p5_protocol.md): P5 selection rules, statistics and RQ2 verdict rule (committed before any validation selection or test run).
- [`docs/g1_report.md`](docs/g1_report.md): the G1 gate report (RQ2 verdict).
- [`docs/p5b_protocol.md`](docs/p5b_protocol.md) and [`docs/g1b_report.md`](docs/g1b_report.md): the P5b follow-up on the fairness-aware RL (liveness mask, FCFS warm start) and its addendum verdict.
- [`docs/p6_protocol.md`](docs/p6_protocol.md): P6 fault model, observation modes, age-aware RL, E5 runs and RQ3 verdict rule (committed before any training or test run).
- [`docs/g2_report.md`](docs/g2_report.md): the G2 gate report (RQ3 verdict).
- [`docs/p7_protocol.md`](docs/p7_protocol.md): P7 streaming pipeline, record schema, E6 checks and results UI rules (committed before any E6 run).
- [`docs/p7_report.md`](docs/p7_report.md): P7 results: E6 checks, wall-clock and simulated latency, the results UI.
- [`docs/FAIR-Rail_Illustrated_Report.pdf`](docs/FAIR-Rail_Illustrated_Report.pdf): the illustrated report, with all 35 figures drawn by [`notebooks/report_figures.ipynb`](notebooks/report_figures.ipynb) from the stored results (PNG and vector PDF of each in `docs/figures/`).

## Rules

Every run is seeded and replayable. Nothing under `data/` is written. Each run stores its commit, config, seed, scenario ID, package versions and input-file hashes (`src/utils/runlog.py`). Unfinished trains are never dropped from metrics, and excluded trains are always listed.
