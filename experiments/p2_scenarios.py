"""P2: generate the R5 scenario set, write the split manifest, and run every
scenario once in the simulator.

The run uses the P1 test driver (greedy dispatcher, critical-first) on the
study configuration (``STUDY_SIM_CONFIG``: slot reservation plus the gridlock
check, D4 as revised in P2) only to show that every scenario runs to
completion or is flagged as deadlocked, and that the checker accepts the trace. Only run
status, unfinished trains, counters and checker results are recorded. Delay
and fairness numbers are **not** computed, so nothing baseline-like is seen
before the P4 pre-registration (D9).

Run:  python -m experiments.p2_scenarios
"""

from __future__ import annotations

import json
import sys
import time

from src.checker import check_trace
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario, generate_all, location_pools, manifest
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p2"
SCEN_DIR = OUT / "scenarios"


def run_one(net: dict, scen: dict, cfg: SimConfig) -> tuple[dict, bytes]:
    snet, restr = apply_scenario(net, scen)
    sim = Simulator(SimInstance.from_network(snet, restr), cfg, seed=scen["seed"])
    t0 = time.perf_counter()
    res = sim.run(GreedyDispatcher("critical_first"))
    wall = time.perf_counter() - t0
    rep = check_trace(snet, res.events, res.trains, restr, headway_s=cfg.headway_s)
    row = {"scenario": scen["id"], "split": scen["split"], "seed": scen["seed"],
           "status": res.status, "t_end_s": res.t_end, "n_unfinished": len(res.unfinished),
           "unfinished": " ".join(map(str, res.unfinished)), "checker_ok": rep.ok,
           "checker_violations": json.dumps(rep.counts, sort_keys=True),
           "epochs": res.counters["epochs"], "holds": res.counters["holds"],
           "rejections": res.counters["rejections"], "wall_s": round(wall, 3)}
    return row, res.trace_bytes("greedy_dispatcher/critical_first")


def main() -> int:
    net = build_network("Konkan")
    pools = location_pools(net)
    scenarios = generate_all(net)
    man = manifest(scenarios, pools)
    SCEN_DIR.mkdir(parents=True, exist_ok=True)
    for s in scenarios:
        write_json(SCEN_DIR / f"{s['id']}.json", s)
    write_json(OUT / "split_manifest.json", man)
    write_csv(OUT / "scenario_index.csv", [{
        "scenario": s["id"], "split": s["split"], "seed": s["seed"],
        "compression": s["compression"], "delay_prob": s["delay_prob"],
        "n_delayed": len(s["initial_delay_s"]),
        "station": s["station_reduction"]["resource"],
        "station_capacity": f"{s['station_reduction']['from_capacity']}->"
                            f"{s['station_reduction']['capacity']}",
        "station_window_s": f"{s['station_reduction']['start_s']}-{s['station_reduction']['end_s']}",
        "section": s["section_closure"]["resource"],
        "closure_window_s": f"{s['section_closure']['start_s']}-{s['section_closure']['end_s']}",
        "label": s["label"]} for s in scenarios])

    cfg = STUDY_SIM_CONFIG
    rows, replay_ok = [], True
    for s in scenarios:
        row, trace = run_one(net, s, cfg)
        _, trace2 = run_one(net, s, cfg)
        row["replay_identical"] = trace == trace2
        replay_ok &= row["replay_identical"]
        rows.append(row)
    write_csv(OUT / "scenario_runs.csv", rows)

    status = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    summary = {
        "label": "simulation, synthetic",
        "driver": "greedy_dispatcher/critical_first (P1 test driver), STUDY_SIM_CONFIG (reservation + gridlock check)",
        "n_scenarios": len(rows),
        "status_counts": status,
        "all_completed_or_deadlock": all(r["status"] in ("completed", "deadlock") for r in rows),
        "checker_all_ok": all(r["checker_ok"] for r in rows),
        "replay_all_identical": replay_ok,
        "manifest_checks": man["checks"],
    }
    write_json(OUT / "scenario_run_summary.json", summary)
    write_json(OUT / "run_metadata_scenarios.json", run_metadata(
        config={"sim": cfg.__dict__, "driver": summary["driver"]},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    print(json.dumps(summary, indent=2))
    ok = (summary["all_completed_or_deadlock"] and summary["checker_all_ok"] and replay_ok
          and all(man["checks"].values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
