# FAIR-Rail: setup and run instructions

How to install FAIR-Rail on a new machine, check that it works, look at the results, and re-run any phase of the study. For what the project is and what it found, see [`README.md`](README.md) and the full report [`docs/FAIR-Rail_Project_Report.pdf`](docs/FAIR-Rail_Project_Report.pdf).

*FAIR-Rail is a simulation study. It is not a real signalling or control system, and every result is labelled "simulation, synthetic".*

---

## 1. What you need

| Requirement | Version | Needed for |
|---|---|---|
| **Python** | 3.11 or newer (developed and tested on **3.13.11**) | everything |
| **Git** | any recent version | cloning |
| **Bash** | Git Bash on Windows; built in on Linux and macOS | the `.sh` batch scripts for P5, P5b and P6 (optional) |
| **Docker** | Docker Desktop (Windows, macOS) or Docker Engine (Linux) | the Kafka broker for P7 streaming (optional) |
| **RAM** | 8 GB is enough; 16 GB is more comfortable | RL training; run at most 2 trainings at a time on 8 GB |
| **Disk** | about 1.3 GB for the environment, about 0.8 GB for the clone (it includes every run trace and model checkpoint) | |

No GPU is needed: everything runs on the CPU, including PyTorch.

## 2. Get the code

```bash
git clone https://github.com/welpiskelp/FAIR-Sched.git
cd FAIR-Sched
```

Run every command below **from the repository root**. The code imports itself as the package `src` (for example `import src.sim`), so it is never installed with `pip install -e .`.

## 3. Install the dependencies

### 3.1 Create a virtual environment

The batch scripts expect the environment in `.venv/` at the repository root.

**Windows (PowerShell or Git Bash):**
```bash
python -m venv .venv
.venv\Scripts\activate          # PowerShell
# source .venv/Scripts/activate  # Git Bash
python -m pip install --upgrade pip
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

With the environment activated, `python` below means the environment's Python.

### 3.2 Install the packages

**Option A: the pinned direct dependencies (recommended).** Install the CPU build of PyTorch first, then everything else:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
```

**Install PyTorch first.** Otherwise, on Linux, `pip` fetches the large CUDA build from PyPI.

**Option B: the exact environment the results were produced with.** `requirements-lock.txt` is the full `pip freeze` of that environment (Python 3.13.11):

```bash
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The extra index is needed because the lock file pins `torch==2.15.0+cpu`.

**What gets installed** (`requirements.txt`):

| Package | Version | Used by |
|---|---|---|
| pytest | 8.3.4 | test suite |
| numpy, pandas | 2.5.5, 3.1.2 | everything after P0 |
| ortools | 9.15.6755 | P2 CP-SAT reference schedule |
| gymnasium | 1.4.0 | P3 shared environment |
| stable-baselines3, sb3-contrib | 2.9.2 | P3 PPO, MaskablePPO |
| torch (CPU) | 2.15.0 | RL policies |
| matplotlib | 3.11.2 | figures |
| confluent-kafka | 2.16.2 | P7 Kafka client |
| streamlit, plotly | 1.68.0, 7.2.0 | P7 results UI |

`scipy` is not used: the Wilcoxon and Holm statistics are implemented in `src/fairness/stats.py`.

### 3.3 Check the installation

```bash
python -m pytest
```

All tests should pass. Two cases need extra explanation:
- **One test is skipped without a broker.** `test_kafka_roundtrip` runs only if a Kafka broker answers (section 5.2). Every other streaming test runs without one.
- **The default temp folder is not writable.** Some machines block it. If pytest fails because of that, give it another folder: `python -m pytest --basetemp=./.pytest_tmp`.

## 4. Look at the results (no computation needed)

Everything below is already in the repository after `git clone`.

| What | Where |
|---|---|
| **Full project report (PDF)** | `docs/FAIR-Rail_Project_Report.pdf` |
| Gate reports and verdicts | `docs/g0_report.md` (RQ1), `docs/g1_report.md` and `docs/g1b_report.md` (RQ2), `docs/g2_report.md` (RQ3), `docs/p7_report.md` |
| Pre-registrations and protocols | `docs/preregistration.md`, `docs/p5_protocol.md`, `docs/p5b_protocol.md`, `docs/p6_protocol.md`, `docs/p7_protocol.md` |
| Definitions and design | `docs/data_validation.md`, `docs/simulator.md`, `docs/definitions.md`, `docs/baselines.md` |
| Result tables and figures | `results/p0/` … `results/p7/` |
| Trained models | `best_model.zip` (the selected checkpoint, used in every evaluation) and `final_model.zip` (the last checkpoint at 1M steps, not selected) in `results/p3/ppo/seed*/`, `results/p5/rl/*/seed*/` and `results/p6/rl/*/seed*/`; Khadilkar Q-tables in `results/p3/khadilkar/` |
| Per-run traces and per-train tables | `results/runs/p3` … `results/runs/p7` (2,505 files) |
| Plan and every dated deviation | `project_plan.md` (§9) |

### The results UI

```bash
streamlit run ui/app.py
```

This opens a browser tab (by default http://localhost:8501). The UI is **read-only**: it only displays stored files. It has six pages; start with **Overview**.

| Page | Question it answers |
|---|---|
| **Overview** | What did the study find? The three verdicts and the main result in two charts, with a glossary. |
| **Watch a run** | What does a dispatcher actually do? An animated replay of any stored run (Play / timeline / follow a train). |
| **Fairness vs delay** | Can a dispatcher be fairer without making everyone later? Each dispatcher on one chart, a plain-words comparison with FCFS, and how long individual trains waited. |
| **Unreliable data** | Does bad data make the dispatcher less fair? Starvation or delay as each message fault gets worse. |
| **Live streaming** | Does the Kafka pipeline reproduce the results, and what is the broker doing right now? |
| **Raw data** | Every stored result file exactly as it is, to check any number. |

A link can open a page directly, for example http://localhost:8501/?page=unreliable-data.

**The live Kafka panel** (on Live streaming) reads the broker every two seconds. It only shows traffic while a streamed run is in progress. To see it move:
1. start the broker (section 5.2);
2. open the Live streaming page;
3. in a second terminal, run `python -m experiments.p7_stream demo` (4 streamed runs of about 20 s each; it writes no result files; `demo 10` for more).

Without the broker, every other page works, and the panel says the broker is not running.

## 5. Re-run the study

### 5.1 What a fresh clone contains, and what it does not

- **Tracked:** input data (`data/`), the scenario set, all summary results, figures, decision files, test-access logs, **every model checkpoint** (`best_model.zip` and `final_model.zip`), the Khadilkar Q-tables, and **every run trace and per-train table** under `results/runs/`.
- **Not tracked** (see `.gitignore`): the warm-start demonstration sets (`results/p5/rl/demos_*.npz`, `results/p6/rl/demos_age.npz`) and `results/p7/stage.log`. The demonstration sets are needed only to retrain a P5b or P6 model from scratch. `demos_age.npz` (419 MB) is over GitHub's 100 MB file limit. To rebuild them: `python -m experiments.p5b_demos` for P5b. `p6_run.sh` builds `demos_age.npz` itself when it is missing.

**Nobody needs to retrain or re-simulate to use the results.** Every analysis script can run straight away on a fresh clone, because the per-train tables it reads (or the traces it rebuilds them from) are in `results/runs/`. Re-running an analysis overwrites its tracked outputs, so `git diff` shows whether anything changed.

### 5.2 Optional: start the Kafka broker (P7 only)

With Docker running:

```bash
docker compose -f docker/kafka-compose.yml up -d     # start (listens on 127.0.0.1:9092)
docker compose -f docker/kafka-compose.yml down      # stop
```

- To use a different address, set the environment variable `FAIRRAIL_KAFKA` (default `127.0.0.1:9092`).
- **Keep the address IPv4.** With Docker Desktop's IPv6 `localhost`, each request took about 50 ms instead of about 0.7 ms.

### 5.3 Commands, phase by phase

Re-run results go into the same `results/` folders, so `git diff` shows any difference from the stored version. Every run is seeded, so re-runs reproduce the stored traces exactly. Where a time is given, it was measured on the development laptop (7.7 GB RAM); "minutes" marks steps whose run time was not recorded. A trailing number such as `3` is the number of worker processes.

| Phase | Command | Time | Output |
|---|---|---|---|
| P0 | `python -m experiments.p0_data_validation` | seconds | `results/p0/` |
| P1 | `python -m experiments.p1_e1_reservation` | under a minute | `results/p1/` |
| P2 | `python -m experiments.p2_free_flow` | seconds | `results/p2/` |
| | `python -m experiments.p2_scenarios` | minutes | scenario set and split check |
| | `python -m experiments.p2_deadlock_avoidance` | minutes | D4 revision evidence |
| | `python -m experiments.p2_reference_schedule` | **about 15 min** | `results/p2/reference/` |
| P3 | `python -m experiments.p3_khadilkar_replication` | minutes | notebook replication |
| | `python -m experiments.p3_train_khadilkar` | minutes | Khadilkar Q-tables |
| | `python -m experiments.p3_train_ppo 0` (then `1`, `2`) | **1–2 h per seed** | `results/p3/ppo/seed*/` |
| | `python -m experiments.p3_training_curves` | seconds | training-curve figure |
| | `python -m experiments.p3_baselines 3` | minutes | all baselines × 100 scenarios, traces in `results/runs/p3/` |
| P4 | `python -m experiments.p4_sensitivity_runs 3` | minutes | sensitivity reruns |
| | `python -m experiments.p4_bias_analysis 3` | minutes | `results/p4/`, G0 decision |
| P5 | `python -m experiments.p5_reward_refs` | minutes | R8 normalisation references |
| | `python -m experiments.p5_heuristic_sweep 2` | minutes (1,580 runs) | R7 sweep on validation |
| | `bash experiments/p5_queue.sh results/p5/rl/jobs_sweep.txt 2` | **about 50 min per training** | RL sweep trainings |
| | `python -m experiments.p5_select heuristic` | seconds | heuristic choice |
| | `python -m experiments.p5_select rl 2` | minutes | RL choice on validation |
| | `python -m experiments.p5_test_eval 3` | minutes (480 runs) | single test evaluation |
| | `python -m experiments.p5_analysis` | minutes | `results/p5/`, G1 decision |
| P5b | `python -m experiments.p5b_demos`, then `bash experiments/p5b_run.sh 3` | **hours** (8 trainings of about 50 min, if retrained) | `results/p5b/` |
| P6 | `bash experiments/p6_run.sh 3` | **5 h or more** (3 trainings of about 1 h 45 min, plus 4,160 test runs) | `results/p6/`, G2 decision |
| P7 | broker up (section 5.2), then `python -m experiments.p7_stream all 3` | **about 35 min** (2,110 s) | `results/p7/`, E6 checks |
| | `python -m experiments.p7_stream demo` | about 20 s per run | traffic for the UI's live panel only; writes no results |

**Notes on the RL batch scripts:**
- **Finished jobs are skipped.** `p5_queue.sh`, `p5b_run.sh` and `p6_run.sh` skip any training whose `run_metadata.json` already exists. On a fresh clone every selected model and its metadata are present, so **the stored models are reused, not retrained.** To retrain a model, delete its folder first (for example `results/p5/rl/fair_l0.25_t20/seed0/`).
- **Interpreter path.** The scripts call `.venv/Scripts/python.exe`, the Windows layout. On Linux or macOS, set the interpreter first: `export PYTHON=.venv/bin/python`.
- **Memory.** Run at most two trainings in parallel on 8 GB of RAM (the trailing `2`).
- **Training stability.** PPO training is unstable by design of the frozen budget (see `docs/baselines.md` §5), and validation selection decides which checkpoint is kept. A retrained model can therefore differ slightly from the stored one: PyTorch training is not bit-for-bit reproducible across machines. The simulator, the heuristics and all analyses are.

### 5.4 Test-set rule

The test scenarios are evaluated once per phase, and every evaluation is logged in `results/p*/test_access_log.csv`. If you re-run a test evaluation, a new row is appended. This is expected, and the row records that the evaluation happened again.

## 6. Repository layout

```text
data/Konkan/        input data (read-only, never modified); other corridors are test fixtures
baselines/          Tracktion_RL.ipynb (Khadilkar 2018 replication, source of the P3 port)
src/data/           loader, itineraries, conflict counter, scenarios
src/sim/            simulator, guard, reference drivers
src/checker/        independent trace checker (never imports src.sim)
src/reference/      CP-SAT reference schedule
src/baselines/      FCFS, MDF, Khadilkar RL, delay-only PPO
src/envs/           Gymnasium environment; faulty-observation environment
src/fairness/       metrics, bias statistics, R7 heuristic, R8 RL, statistics
src/faults/         fault channel, belief views, estimator, teacher
src/streaming/      Kafka pipeline: schema, fault stage, links
src/ui/, ui/        read-only results UI (Streamlit)
docker/             single-node Kafka broker (compose file)
experiments/        run and analysis scripts, one or more per phase
docs/               protocols, definitions, gate reports, full PDF report
tests/              pytest suite
results/p0–p7/      tracked results and models; results/runs/ holds every run trace and per-train table
```

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the repository root, with `python -m experiments.<name>` (not `python experiments/<name>.py`). |
| pip downloads a multi-GB CUDA PyTorch | Install the CPU build first (section 3.2, option A), or use the `--extra-index-url` of option B. |
| `torch==2.15.0+cpu` not found | Add `--extra-index-url https://download.pytorch.org/whl/cpu` when installing from `requirements-lock.txt`. |
| pytest cannot create temp folders | `python -m pytest --basetemp=./.pytest_tmp` |
| `bash: .venv/Scripts/python.exe: not found` (Linux/macOS) | `export PYTHON=.venv/bin/python` before running the `.sh` scripts. |
| Training is killed or the machine stalls | Lower the parallelism (`… 1` instead of `… 2`). The project's RL runs were done two at a time on 7.7 GB of RAM. |
| P7 cannot reach Kafka | Start Docker and the broker (section 5.2). Check with `docker ps` that `fairrail-kafka` is running. Use `127.0.0.1`, not `localhost`. |
| UI panel says data is "not in this checkout" | That panel reads `results/runs/`. Check that the clone is complete (`git status`, `git pull`). If you deleted the files, re-run the matching phase (section 5.3). |
| Analysis script cannot find traces | They are in `results/runs/` in a complete clone. If they were deleted, run that phase's run scripts first (section 5.3). |
