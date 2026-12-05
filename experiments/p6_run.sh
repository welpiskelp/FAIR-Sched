#!/usr/bin/env bash
# P6 end to end (docs/p6_protocol.md): demonstrations for the age-aware RL,
# its three trainings, the single E5 test evaluation, the G2 analysis.
# Usage: bash experiments/p6_run.sh [parallel trainings / workers, default 3]
# Safe to rerun: finished steps are skipped (the test step refuses to run
# twice once results/p6/test_runs.csv exists).
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/Scripts/python.exe}"
PAR="${1:-3}"
if [ ! -f results/p6/rl/demos_age.npz ]; then "$PY" -m experiments.p6_demos "$PAR"; fi
RL_DIR=results/p6/rl bash experiments/p5_queue.sh results/p6/rl/jobs_p6.txt "$PAR"
for s in 0 1 2; do
  if [ ! -f "results/p6/rl/p6_age_l0.25_t20/seed$s/run_metadata.json" ]; then
    echo "training p6_age_l0.25_t20 seed $s did not finish: see results/p6/rl/logs/"; exit 1
  fi
done
if [ ! -f results/p6/test_runs.csv ]; then "$PY" -m experiments.p6 test "$PAR"; fi
"$PY" -m experiments.p6 analysis
