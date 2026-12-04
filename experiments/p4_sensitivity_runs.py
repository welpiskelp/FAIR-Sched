"""P4: simulator reruns for the pre-registered sensitivity analyses (E2).

Only the four heuristics (FCFS x3, MDF) are rerun, on the **test** scenarios
(the primary analysis split), under two alternative configurations:

* ``d2_min_tt``: D2 rule (b), run time ``min(TTRunTime, MinRunTime)``, study
  simulator configuration otherwise. The RL baselines were trained on rule
  (a) and are not rerun (``docs/preregistration.md`` §6).
* ``reservation_off``: no slot reservation and no gridlock check. Diagnostic
  only: never used for the G0 decision.

Traces go to ``results/runs/p4/<config>/<policy>/<scenario>.jsonl.gz``; the run
list with status and checker results to ``results/p4/sensitivity_runs.csv``.
Test access is appended to ``results/p4/test_access_log.csv``.

Run:  python -m experiments.p4_sensitivity_runs [workers]
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import Pool

from src.baselines.heuristics import FCFS, MDF
from src.checker import check_trace
from src.data.itinerary import SENSITIVITY_RUN_TIME_RULE
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import write_csv

OUT = REPO_ROOT / "results" / "p4"
RUNS = REPO_ROOT / "results" / "runs" / "p4"
SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
HEURISTICS = ["fcfs_train_id", "fcfs_entry_time", "fcfs_random", "mdf"]
CONFIGS = {
    "d2_min_tt": (SENSITIVITY_RUN_TIME_RULE, STUDY_SIM_CONFIG),
    "reservation_off": ("min", replace(STUDY_SIM_CONFIG, reservation=False, gridlock_check=False)),
}


def policy(name: str, seed: int):
    return MDF() if name == "mdf" else FCFS(name[5:], seed=seed)


def run_job(job):
    cfg_name, pol_name, scen_id = job
    rule, cfg = CONFIGS[cfg_name]
    net = build_network("Konkan", rule=rule)
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(net, scen)
    t0 = time.perf_counter()
    res = Simulator(SimInstance.from_network(snet, restr), cfg, seed=scen["seed"]).run(policy(pol_name, scen["seed"]))
    wall = time.perf_counter() - t0
    rep = check_trace(snet, res.events, res.trains, restr, headway_s=cfg.headway_s)
    path = RUNS / cfg_name / pol_name / f"{scen_id}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=6) as fh:
        fh.write(res.trace_bytes(pol_name))
    return {"config": cfg_name, "rule": rule, "policy": pol_name, "scenario": scen_id,
            "split": scen["split"], "sim_seed": scen["seed"], "status": res.status,
            "n_unfinished": len(res.unfinished), "checker_ok": rep.ok,
            "checker_violations": json.dumps(rep.counts, sort_keys=True), "wall_s": round(wall, 3),
            "trace": path.relative_to(REPO_ROOT).as_posix()}


def main(workers: int = 4) -> int:
    scen_ids = sorted(p.stem for p in SCEN.glob("test-*.json"))
    log = OUT / "test_access_log.csv"
    import csv
    prev = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []
    write_csv(log, prev + [{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "phase": "P4", "what": "sensitivity reruns (heuristics only)",
                            "n_test_scenarios": len(scen_ids), "configs": " ".join(CONFIGS)}])
    jobs = [(c, p, s) for c in CONFIGS for p in HEURISTICS for s in scen_ids]
    with Pool(workers) as pool:
        rows = pool.map(run_job, jobs, chunksize=4)
    write_csv(OUT / "sensitivity_runs.csv", rows)
    for c in CONFIGS:
        for p in HEURISTICS:
            rs = [r for r in rows if r["config"] == c and r["policy"] == p]
            print(c, p, {s: sum(r["status"] == s for r in rs) for s in ("completed", "deadlock", "horizon")},
                  "checker failures", sum(not r["checker_ok"] for r in rs))
    return 0 if all(r["checker_ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 4))
