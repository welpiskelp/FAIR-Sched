"""P2: CP-SAT reference schedule for the base Konkan timetable (reference only).

Builds the deterministic CP-SAT model of ``src/reference/cpsat.py``, warm
started from the P1 greedy dispatcher's trace (critical-first, reservation
on), and records status, objective, bound and gap. The schedule is written
as a P1-schema trace and passed through the independent checker.

No fairness or delay metrics are computed here: baseline-like results are
not looked at before the P4 pre-registration (D9).

Run:  python -m experiments.p2_reference_schedule [deterministic_time]
"""

from __future__ import annotations

import sys

from src.checker import check_trace
from src.data.itinerary import build_itineraries
from src.data.loader import DATA_ROOT, REPO_ROOT, load_corridor
from src.data.network import network_from_itineraries
from src.reference.cpsat import hint_from_events, solve_reference
from src.sim import SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher
from src.sim.simulator import SimResult
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p2" / "reference"
DET_TIME = 120.0
WORKERS = 8
SEED = 0


def main(det_time: float = DET_TIME) -> int:
    corridor = load_corridor("Konkan")
    itins = build_itineraries(corridor)
    net = network_from_itineraries(corridor, itins)
    tt = {t.train_id: list(t.tt_arr) for t in itins.trains}

    cfg = SimConfig()
    greedy = Simulator(SimInstance.from_network(net), cfg).run(GreedyDispatcher("critical_first"))
    if greedy.status != "completed":
        print("greedy hint did not complete:", greedy.status)
        return 1
    hint = hint_from_events(net, greedy.events)
    hint_obj = sum(max(0, hint[t.train_id][2 * k] - a)
                   for t in itins.trains for k, a in enumerate(t.tt_arr))
    ff_lb = sum(max(0, x - a) for t in itins.trains
                for x, a in zip(t.free_flow_schedule()[0], t.tt_arr))

    ref = solve_reference(net, tt, headway_s=cfg.headway_s, hint=hint, workers=WORKERS,
                          det_time=det_time, seed=SEED)
    log = {
        "label": "simulation, synthetic",
        "instance": net["name"],
        "status": ref.status,
        "objective_min": ref.objective_min,
        "best_bound_min": ref.best_bound_min,
        "gap": ref.gap,
        "wall_s": round(ref.wall_s, 1),
        "deterministic_time": ref.deterministic_time,
        "params": ref.params,
        "hint_objective_min": hint_obj,
        "free_flow_lower_bound_min": ff_lb,
        "objective": "sum over trains and stations of max(0, arrival - TTArr), minutes",
    }
    if ref.objective_min is None:
        write_json(OUT / "solver_log.json", log)
        print("no solution:", ref.status)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    events, trains = ref.events(net), ref.trains(net)
    rep = check_trace(net, events, trains, headway_s=cfg.headway_s)
    log["checker_ok"] = rep.ok
    log["checker_violations"] = rep.counts
    t_end = max(e["t"] for e in events)
    SimResult(instance=net["name"], seed=SEED, config={"reference": "cpsat", **ref.params},
              guard="none", status="completed", t_end=t_end, events=events, trains=trains,
              counters={}).write_trace(OUT / "reference_trace.jsonl", policy="cpsat_reference")
    write_csv(OUT / "reference_schedule.csv", [
        {"train": tid, "pos": j, "resource": name, "enter_min": ts[j]}
        for tid, ts in sorted(ref.enter_min.items())
        for j, name in enumerate(_names(net, tid))])
    write_json(OUT / "solver_log.json", log)
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"det_time": det_time, "workers": WORKERS, "headway_s": cfg.headway_s},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()], seed=SEED))
    print({k: log[k] for k in ("status", "objective_min", "best_bound_min", "gap", "wall_s",
                               "checker_ok", "checker_violations")})
    return 0 if rep.ok else 1


def _names(net, tid):
    from src.fairness.metrics import _routes
    return _routes(net)[tid][0]


if __name__ == "__main__":
    sys.exit(main(float(sys.argv[1]) if len(sys.argv) > 1 else DET_TIME))
