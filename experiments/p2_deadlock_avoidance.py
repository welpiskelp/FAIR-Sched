"""P2: deadlock avoidance, P1 rule (slot reservation) vs revised D4 (slot
reservation plus the gridlock check), on the R5 scenarios and on the provided
perturbed timetables (Konkan 1-10, HYP-3 1-10; D3 replication use only).

Four simulator test drivers are used (not the study baselines). Recorded per
run: status, checker result, and the number of holds caused by deadlock
avoidance versus all holds. No delay or fairness numbers are computed (D9).

Run:  python -m experiments.p2_deadlock_avoidance
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from src.checker import check_trace
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator
from src.sim.guard import AVOIDANCE_REASONS
from src.sim.policies import AlwaysMove, GreedyDispatcher, PerTrainAdapter
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p2"
CONFIGS = {"p1_reservation": SimConfig(), "study_reservation_gridlock": STUDY_SIM_CONFIG}
DRIVERS = {
    "greedy_critical_first": lambda: GreedyDispatcher("critical_first"),
    "greedy_train_index": lambda: GreedyDispatcher("train_index"),
    "greedy_random": lambda: GreedyDispatcher("random", seed=1),
    "per_train_always_move": lambda: PerTrainAdapter(AlwaysMove(), "critical_first"),
}


def cases():
    net = build_network("Konkan")
    for f in sorted((OUT / "scenarios").glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        snet, restr = apply_scenario(net, s)
        yield "scenarios", s["id"], snet, restr, s["seed"]
    for k in range(1, 11):
        yield "konkan_perturbed", f"Konkan-{k}", build_network("Konkan", perturbed=k), [], 100 + k
    for k in range(1, 11):
        yield ("hyp3_perturbed", f"HYP-3-{k}",
               build_network("HYP-3", perturbed=k, check_constant_columns=False), [], 100 + k)


def main() -> int:
    rows = []
    for group, case, net, restr, seed in cases():
        inst = SimInstance.from_network(net, restr)
        for cname, cfg in CONFIGS.items():
            for dname, mk in DRIVERS.items():
                res = Simulator(inst, cfg, seed=seed).run(mk())
                rep = check_trace(net, res.events, res.trains, restr, headway_s=cfg.headway_s)
                holds = Counter(e["reason"] for e in res.events if e["ev"] == "hold")
                rows.append({"group": group, "case": case, "config": cname, "driver": dname,
                             "status": res.status, "n_unfinished": len(res.unfinished),
                             "checker_ok": rep.ok, "holds": res.counters["holds"],
                             "avoidance_holds": sum(holds[r] for r in AVOIDANCE_REASONS),
                             "gridlock_holds": holds["gridlock"]})
    write_csv(OUT / "deadlock_avoidance_runs.csv", rows)
    summary = []
    for group in ("scenarios", "konkan_perturbed", "hyp3_perturbed"):
        for cname in CONFIGS:
            for dname in DRIVERS:
                rs = [r for r in rows if (r["group"], r["config"], r["driver"]) == (group, cname, dname)]
                summary.append({"group": group, "config": cname, "driver": dname, "runs": len(rs),
                                "deadlocks": sum(r["status"] == "deadlock" for r in rs),
                                "horizon": sum(r["status"] == "horizon" for r in rs),
                                "checker_failures": sum(not r["checker_ok"] for r in rs),
                                "holds": sum(r["holds"] for r in rs),
                                "avoidance_holds": sum(r["avoidance_holds"] for r in rs)})
    write_csv(OUT / "deadlock_avoidance_summary.csv", summary)
    write_json(OUT / "run_metadata_deadlock_avoidance.json", run_metadata(
        config={k: v.__dict__ for k, v in CONFIGS.items()} | {"drivers": list(DRIVERS)},
        data_files=[p for c in ("Konkan", "HYP-3") for p in (DATA_ROOT / c).rglob("*")
                    if p.is_file()]))
    for r in summary:
        print(f"{r['group']:17s} {r['config']:27s} {r['driver']:22s} deadlocks {r['deadlocks']:2d}/"
              f"{r['runs']}  checker_fail {r['checker_failures']}  avoidance holds "
              f"{r['avoidance_holds']:7d} / {r['holds']}")
    study = [r for r in summary if r["config"] == "study_reservation_gridlock"]
    ok = all(r["deadlocks"] == 0 and r["horizon"] == 0 and r["checker_failures"] == 0 for r in study)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
