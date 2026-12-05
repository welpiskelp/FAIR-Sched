#!/usr/bin/env bash
# P5b end to end (docs/p5b_protocol.md): round A trainings, lambda choice on
# validation, round B trainings, single test evaluation, analysis.
# Usage: bash experiments/p5b_run.sh [parallel trainings, default 3]
# Safe to rerun: finished trainings are skipped; the test step refuses to
# run twice (it stops if results/p5b/test_runs.csv exists).
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/Scripts/python.exe}"
PAR="${1:-3}"
bash experiments/p5_queue.sh results/p5/rl/jobs_p5b_a.txt "$PAR"
if [ ! -f results/p5b/selected.json ]; then "$PY" -m experiments.p5b select 3; fi
bash experiments/p5_queue.sh results/p5/rl/jobs_p5b_b.txt "$PAR"
if [ ! -f results/p5b/test_runs.csv ]; then "$PY" -m experiments.p5b test 3; fi
"$PY" -m experiments.p5b analysis
