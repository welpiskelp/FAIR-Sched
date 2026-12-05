#!/usr/bin/env bash
# P5: run RL training jobs ("<config> <seed>" per line in $1) with $2 in parallel.
# Each job logs to $RL_DIR/logs/<config>_s<seed>.log (RL_DIR defaults to
# results/p5/rl; P6 uses results/p6/rl); a job whose run_metadata.json
# already exists is skipped.
cd "$(dirname "$0")/.."
jobs_file="$1"; par="${2:-2}"
export RL_DIR="${RL_DIR:-results/p5/rl}"
mkdir -p "$RL_DIR/logs"
grep -v '^\s*$' "$jobs_file" | xargs -P "$par" -L 1 bash -c '
  cfg="$0"; seed="$1"; d="$RL_DIR/$cfg/seed$seed"
  if [ -f "$d/run_metadata.json" ]; then echo "skip $cfg $seed"; exit 0; fi
  echo "start $cfg $seed $(date -u +%FT%TZ)"
  "${PYTHON:-.venv/Scripts/python.exe}" -m experiments.p5_train_rl "$cfg" "$seed" > "$RL_DIR/logs/${cfg}_s${seed}.log" 2>&1
  echo "done $cfg $seed rc=$? $(date -u +%FT%TZ)"
'
