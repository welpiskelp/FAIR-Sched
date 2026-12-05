"""P5 E3/E4: run every final configuration **once** on the 40 test scenarios
(docs/p5_protocol.md §5). Final configurations come from
``results/p5/selected.json`` (chosen on validation):

* heuristic: the setting chosen per tau, and at tau = 20 min the chosen
  setting with each non-zero weight set to 0 in turn (E4). The all-zero
  setting is the base policy, whose P3 test runs already exist;
* RL: the config chosen per tau and the two E4 ablations, training seeds 0, 1, 2.

The access is logged first in ``results/p5/test_access_log.csv``, with the
SHA-256 of the protocol and of ``selected.json``. Baseline test runs are not
repeated (P3 runs, P4 cache). Traces go to ``results/runs/p5/`` (untracked).

Outputs: ``results/p5/test_runs.csv``, ``results/runs/p5/test_tables.csv.gz``.

Run:  python -m experiments.p5_test_eval [workers]
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

from experiments.p5_common import RUNS, SCEN, heur_spec, run_job, write_rows
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.fairness.rl_config import PRIMARY_TAU_S, SEEDS
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p5"


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_specs(sel: dict) -> dict[str, list[str]]:
    """{group name: member specs} of every final configuration."""
    groups: dict[str, list[str]] = {}
    for tau, c in sel["heuristic"].items():
        groups[f"heur_t{int(tau) // 60}"] = [c["spec"]]
    _, ww, wd, wm, tau = sel["heuristic"][str(PRIMARY_TAU_S)]["spec"].split(":")
    w = [float(ww), float(wd), float(wm)]
    for k, label in enumerate(("no_wait", "no_den", "no_move")):
        if w[k] != 0:
            v = list(w)
            v[k] = 0
            if any(v):
                groups[f"heur_t20_{label}"] = [heur_spec(*v, int(tau))]
    seeds_by_tau = sel.get("rl_seeds_by_tau", {})
    for tau, c in sel["rl"].items():
        groups[f"rl_t{int(tau) // 60}"] = [f"rl:{c['config']}:{s}" for s in seeds_by_tau.get(tau, SEEDS)]
    for label, name in sel["rl_ablations"].items():
        groups[f"rl_t20_{label[4:]}"] = [f"rl:{name}:{s}" for s in SEEDS]
    return groups


def main(workers: int = 2) -> int:
    sel_path = OUT / "selected.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    groups = final_specs(sel)
    specs = sorted({s for m in groups.values() for s in m})
    for s in specs:
        if s.startswith("rl:"):
            _, name, seed = s.split(":")
            if not (OUT / "rl" / name / f"seed{seed}" / "best_model.zip").exists():
                raise SystemExit(f"missing trained model for {s}")
    test = sorted(p.stem for p in SCEN.glob("test-*.json"))
    log = OUT / "test_access_log.csv"
    prev = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []
    write_csv(log, prev + [{
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": "P5",
        "configurations": " ".join(specs), "n_test_scenarios": len(test),
        "protocol_sha256": sha(REPO_ROOT / "docs" / "p5_protocol.md"),
        "selected_sha256": sha(sel_path),
        "purpose": "single test evaluation of the final configurations chosen on validation"}])
    jobs = [(s, sc, True) for s in specs for sc in test]
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        out = pool.map(run_job, jobs, chunksize=4)
    runs = [r for r, _ in out]
    write_csv(OUT / "test_runs.csv", runs)
    write_rows(RUNS / "test_tables.csv.gz", [x for _, rs in out for x in rs])
    write_json(OUT / "test_groups.json", groups)
    write_json(OUT / "test_run_metadata.json", run_metadata(
        config={"groups": groups, "scenarios": test, "workers": workers,
                "wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    bad = sum(not r["checker_ok"] for r in runs)
    print(f"{len(runs)} test runs, checker failures {bad}, deadlocks "
          f"{sum(r['status'] == 'deadlock' for r in runs)}, horizon "
          f"{sum(r['status'] == 'horizon' for r in runs)}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
