# FAIR-Rail

Do dispatch policies starve individual trains on a single-track corridor, and can that be reduced?

A simulation study on the Konkan corridor. It is **not** a real signalling or control system. All scenarios and results are labelled "simulation, synthetic".

## Status

| Phase | Content | State |
|---|---|---|
| P0 | Repo setup, data validation, decisions D1–D3 | Done |
| P1 | Simulator, guard, checker (E1), decisions D4–D5 | Done, awaiting review |
| P2–P7 | See the project plan | Not started |

## Setup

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
python -m pytest                              # the whole test suite
python -m experiments.p0_data_validation      # P0 data analysis -> results/p0/
python -m experiments.p1_e1_reservation       # P1 reservation on/off replication -> results/p1/
```

## Layout

```text
data/Konkan/        input data (read-only, never modified)
data/...            other corridors: test fixtures only
baselines/          Tracktion_RL.ipynb (Khadilkar 2018 replication, source for the P3 port)
src/data/           loader, itinerary builder, conflict counter        (P0)
src/sim/            simulator, guard, reference drivers                 (P1)
src/checker/        independent trace checker (never imports src.sim)   (P1)
src/baselines/      FCFS, MDF, Khadilkar RL, delay-only PPO             (P3)
src/envs/           Gymnasium environment                               (P3)
src/fairness/       metrics (P2), fairness heuristic and RL             (P5)
src/streaming/      streaming pipeline                                  (P7, future)
src/utils/          run provenance and CSV/JSON logging
experiments/        analysis and experiment scripts
docs/               validation, definitions, pre-registration, gate reports
tests/              pytest suite
results/            result files (results/p0/ is tracked; results/runs/ is not)
```

## Documents

- [`docs/data_validation.md`](docs/data_validation.md): P0 findings, decisions D1 (exclusions), D2 (enforced run time) and D3 (use of the perturbed timetables), and the timetable conflict count.
- [`docs/simulator.md`](docs/simulator.md): simulator model, decision interface, guard and checker codes, trace schema, decisions D4 (reservation) and D5 (seconds).
- [`docs/e1_report.md`](docs/e1_report.md): E1 results and the reservation on/off replication.

## Rules

Every run is seeded and replayable. Nothing under `data/` is written. Each run stores its commit, config, seed, scenario ID, package versions and input-file hashes (`src/utils/runlog.py`). Unfinished trains are never dropped from metrics, and excluded trains are always listed.
