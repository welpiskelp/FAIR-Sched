"""P1 / E1: reservation on vs off on the 10 provided perturbed Konkan timetables.

Plan P1 check: with a greedy dispatcher, roughly reproduce the notebook
(about 10/10 deadlocks without reservation, 0/10 with it; notebook mean
J = 27.47 min with reservation, critical-first, D3 replication use only).

Two greedy drivers are run:

* ``greedy_dispatcher``: central dispatcher, moves guard-feasible trains in
  critical-first order (the P1 decision interface);
* ``per_train_always_move``: the notebook's ``policy='greedy'``: every ready
  train in critical-first order tries to move; infeasible tries are rejected
  by the guard and the train is held.

J is the notebook's objective (Khadilkar 2018 Eq. 2): over every departure
from a resource, ``max(0, t_dep - due) / priority``, averaged over all
departures, in minutes, with ``due`` the free-flow departure time under
rule D2 (a). Deadlocked runs have J = inf, as in the notebook.

Every trace goes through the independent checker, and every run is
replayed once to confirm a byte-identical trace.

Also runs HYP-3 (perturbed, reservation on), where the notebook reports
1/10 deadlocks from two full stations facing each other.

Run:  python -m experiments.p1_e1_reservation
"""

from __future__ import annotations

import statistics as stats
import sys
import time

from src.checker import check_trace_lines
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.sim import SimConfig, SimInstance, Simulator
from src.sim.policies import AlwaysMove, GreedyDispatcher, PerTrainAdapter
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p1"
NOTEBOOK = {"Konkan": {"reserve_off_deadlocks": 10, "reserve_on_deadlocks": 0,
                       "reserve_on_mean_J": 27.47},
            "HYP-3": {"reserve_on_deadlocks": 1, "reserve_on_mean_J": 2.46}}


def notebook_J(net: dict, result) -> float:
    """Khadilkar Eq. 2 as computed in the notebook, in minutes."""
    if result.status != "completed":
        return float("inf")
    due, prio, n_dep = {}, {}, 0
    for tr in net["trains"]:
        stays = []
        for j, h in enumerate(tr["halt_s"]):
            stays.append(h)
            if j < len(tr["run_s"]):
                stays.append(tr["run_s"][j])
        clock, d = tr["entry_s"], []
        for s in stays:
            clock += s
            d.append(clock)
        due[tr["id"]] = d
        prio[tr["id"]] = tr["priority"]
        n_dep += len(stays)
    pos = {tid: -1 for tid in due}
    total = 0.0
    for e in result.events:
        if e["ev"] == "enter":
            pos[e["train"]] = 0
        elif e["ev"] in ("move", "exit"):
            tid = e["train"]
            total += max(0, e["t"] - due[tid][pos[tid]]) / prio[tid]
            pos[tid] += 1
    return total / n_dep / 60.0


def policies():
    return {"greedy_dispatcher": lambda: GreedyDispatcher("critical_first"),
            "per_train_always_move": lambda: PerTrainAdapter(AlwaysMove(), "critical_first")}


def run_one(net: dict, reservation: bool, make_policy, seed: int):
    cfg = SimConfig(reservation=reservation)
    t0 = time.perf_counter()
    res = Simulator(SimInstance.from_network(net), cfg, seed=seed).run(make_policy())
    wall = time.perf_counter() - t0
    replay = Simulator(SimInstance.from_network(net), cfg, seed=seed).run(make_policy())
    rep = check_trace_lines(net, res.trace_lines(), headway_s=cfg.headway_s)
    dl = next((e for e in res.events if e["ev"] == "deadlock"), None)
    return {
        "status": res.status,
        "deadlock": res.status == "deadlock",
        "unfinished": len(res.unfinished),
        "deadlock_detected_min": round(dl["t"] / 60, 1) if dl else "",
        "last_progress_min": round(dl["since"] / 60, 1) if dl else "",
        "J_min": round(notebook_J(net, res), 3),
        "moves": res.counters["moves"] + res.counters["entries"] + res.counters["exits"],
        "holds": res.counters["holds"],
        "guard_rejections": res.counters["rejections"],
        "checker_violations": len(rep.violations),
        "replay_identical": res.trace_bytes() == replay.trace_bytes(),
        "wall_s": round(wall, 3),
    }


def main() -> int:
    rows = []
    for corridor, ks, reservations, kw in (
            ("Konkan", range(1, 11), (False, True), {}),
            ("HYP-3", range(1, 11), (False, True), {"check_constant_columns": False})):
        for k in ks:
            net = build_network(corridor, perturbed=k, **kw)
            for reservation in reservations:
                for pname, make in policies().items():
                    r = run_one(net, reservation, make, seed=100 + k)
                    rows.append({"corridor": corridor, "timetable": k,
                                 "reservation": reservation, "policy": pname, **r})
                    print(f"{corridor} k={k:2d} reserve={reservation!s:5} {pname:22s} "
                          f"{r['status']:9s} J={r['J_min']} viol={r['checker_violations']} "
                          f"replay={r['replay_identical']}")

    summary = []
    for corridor in ("Konkan", "HYP-3"):
        for reservation in (False, True):
            for pname in policies():
                g = [r for r in rows if r["corridor"] == corridor and
                     r["reservation"] == reservation and r["policy"] == pname]
                ok = [r["J_min"] for r in g if not r["deadlock"]]
                summary.append({
                    "corridor": corridor, "reservation": reservation, "policy": pname,
                    "runs": len(g), "deadlocks": sum(r["deadlock"] for r in g),
                    "mean_J_min_completed": round(stats.fmean(ok), 2) if ok else "",
                    "checker_violations": sum(r["checker_violations"] for r in g),
                    "guard_rejections": sum(r["guard_rejections"] for r in g),
                    "all_replays_identical": all(r["replay_identical"] for r in g),
                })
    for s in summary:
        print(s)

    write_csv(OUT / "e1_reservation_runs.csv", rows)
    write_csv(OUT / "e1_reservation_summary.csv", summary)
    write_json(OUT / "e1_reservation_notebook_reference.json", NOTEBOOK)
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"script": "experiments/p1_e1_reservation.py", "sim": SimConfig().__dict__,
                "seeds": "100 + k"},
        data_files=[p for c in ("Konkan", "HYP-3") for p in (DATA_ROOT / c).rglob("*")
                    if p.is_file()]))
    bad = sum(r["checker_violations"] for r in rows) + sum(not r["replay_identical"] for r in rows)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
