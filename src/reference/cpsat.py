"""CP-SAT reference schedule (requirements §4, plan P2). Reference only, not a policy.

A conflict-free timed schedule for every train of a network description,
minimising deviation from the desired timetable. Desired times are the
timetable arrival times ``TTArr``; deviation is total arrival lateness at
every station of every route, ``sum max(0, arr - TTArr)``, in minutes.

Model (time unit: minutes; the data is in whole minutes, decision D5 keeps
the simulator in seconds, so every time here is a multiple of 60 s):

* ``s[i][j]``: the time train *i* enters resource *j* of its route
  (station, section, station, ...). ``s[i][0] >= entry``.
* ``s[i][j+1] >= s[i][j] + stay[i][j]`` (minimum halt / D2 run time). The
  train holds resource *j* until it enters *j+1*. It leaves the
  destination exactly ``stay`` after arriving, as in the simulator.
* Each occupancy is an interval ``[s[i][j], leave + headway)``, so a
  released track stays blocked for the headway (simulator §1).
  Sections: no-overlap (capacity 1). Stations: cumulative with the
  station capacity. This is the same capacity-plus-headway rule the P1
  checker enforces.
* The D4 reservation rule is a deadlock-avoidance rule for online
  policies. A complete timed schedule cannot deadlock, so it is not
  imposed here.

The solve is deterministic: a fixed number of workers with interleaved
search and a deterministic-time limit. A greedy simulation trace can be
given as a hint (warm start).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ortools.sat.python import cp_model

from src.fairness.metrics import _routes

MIN = 60


@dataclass
class ReferenceResult:
    status: str
    objective_min: float | None
    best_bound_min: float
    gap: float | None             # (objective - bound) / objective
    wall_s: float
    deterministic_time: float
    params: dict
    enter_min: dict[int, list[int]]   # train -> entry time per route resource
    exit_min: dict[int, int]

    def events(self, net: dict) -> list[dict]:
        """Trace events (P1 schema, seconds) for the checker and the metrics."""
        routes = _routes(net)
        ev = []
        for tid, ts in self.enter_min.items():
            names = routes[tid][0]
            ev.append((ts[0] * MIN, 2, tid, {"ev": "enter", "to": names[0]}))
            for j in range(1, len(names)):
                ev.append((ts[j] * MIN, 1, tid, {"ev": "move", "from": names[j - 1],
                                                 "to": names[j], "reserve": None}))
            ev.append((self.exit_min[tid] * MIN, 0, tid, {"ev": "exit", "from": names[-1]}))
        # Stable sort on time only: a train's own events stay in route order
        # (a zero-stay station is entered and left at the same second). Across
        # trains, the headway in the model makes the order at equal times moot.
        ev.sort(key=lambda x: x[0])
        return [{"t": t, "train": tid, **e} for t, _, tid, e in ev]

    def trains(self, net: dict) -> list[dict]:
        routes = _routes(net)
        return [{"train": tid, "status": "finished", "entered_s": ts[0] * MIN,
                 "exited_s": self.exit_min[tid] * MIN, "last_resource": routes[tid][0][-1]}
                for tid, ts in self.enter_min.items()]


def _minutes(x: int, what: str) -> int:
    if x % MIN:
        raise ValueError(f"{what}={x}s is not a whole minute")
    return x // MIN


def solve_reference(net: dict, tt_arr_min: dict[int, list[int]], headway_s: int = 60,
                    horizon_h: int = 72, hint: dict[int, list[int]] | None = None,
                    workers: int = 8, det_time: float = 600.0,
                    seed: int = 0, deterministic: bool = True,
                    wall_limit_s: float | None = None) -> ReferenceResult:
    """Solve the reference schedule.

    ``tt_arr_min``: desired arrival per station of each route (minutes).
    ``hint``: optional entry time (minutes) per route resource, e.g. from a
    greedy simulation trace.
    """
    routes = _routes(net)
    h = _minutes(headway_s, "headway")
    last_entry = max(_minutes(int(tr["entry_s"]), "entry") for tr in net["trains"])
    H = last_entry + horizon_h * 60

    m = cp_model.CpModel()
    s, ends, by_res = {}, {}, {}
    lateness = []
    for tr in net["trains"]:
        tid = int(tr["id"])
        names, stays = routes[tid]
        stays = [_minutes(x, "stay") for x in stays]
        entry = _minutes(int(tr["entry_s"]), "entry")
        sv = [m.NewIntVar(entry, H, f"s_{tid}_{j}") for j in range(len(names))]
        end = m.NewIntVar(entry, H, f"exit_{tid}")
        for j in range(len(names)):
            leave = sv[j + 1] if j + 1 < len(names) else end
            if j + 1 < len(names):
                m.Add(leave >= sv[j] + stays[j])
            else:
                m.Add(leave == sv[j] + stays[j])
            size = m.NewIntVar(stays[j] + h, H, f"z_{tid}_{j}")
            busy_end = m.NewIntVar(entry, H + h, f"b_{tid}_{j}")
            m.Add(busy_end == leave + h)
            iv = m.NewIntervalVar(sv[j], size, busy_end, f"iv_{tid}_{j}")
            by_res.setdefault(names[j], []).append(iv)
        for k, st_t in enumerate(tt_arr_min[tid]):
            late = m.NewIntVar(0, H, f"late_{tid}_{k}")
            m.Add(late >= sv[2 * k] - st_t)
            lateness.append(late)
        s[tid], ends[tid] = sv, end
        if hint and tid in hint:
            for v, x in zip(sv, hint[tid]):
                m.AddHint(v, x)
            m.AddHint(end, hint[tid][-1] + stays[-1])

    caps = {name: int(c) for name, c in net["stations"]}
    for res, ivs in by_res.items():
        if "|" in res:
            m.AddNoOverlap(ivs)   # Konkan sections: capacity 1 (asserted below)
        else:
            m.AddCumulative(ivs, [1] * len(ivs), caps[res])
    if any(int(c) != 1 for c in net["section_capacity"]):
        raise ValueError("reference model assumes section capacity 1")
    m.Minimize(sum(lateness))

    solver = cp_model.CpSolver()
    p = solver.parameters
    p.num_workers = workers
    p.interleave_search = deterministic
    p.max_deterministic_time = det_time
    if wall_limit_s is not None:
        p.max_time_in_seconds = wall_limit_s
    p.random_seed = seed
    params = {"num_workers": workers, "interleave_search": deterministic,
              "max_deterministic_time": det_time, "max_time_in_seconds": wall_limit_s,
              "random_seed": seed,
              "headway_min": h, "horizon_min": H, "objective": "sum arrival lateness vs TTArr (min)",
              "hint": hint is not None}
    t0 = time.perf_counter()
    code = solver.Solve(m)
    wall = time.perf_counter() - t0
    status = solver.StatusName(code)
    if code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ReferenceResult(status, None, solver.BestObjectiveBound(), None, wall,
                               solver.deterministic_time, params, {}, {})
    obj, bound = solver.ObjectiveValue(), solver.BestObjectiveBound()
    gap = (obj - bound) / obj if obj > 0 else 0.0
    return ReferenceResult(
        status, obj, bound, gap, wall, solver.deterministic_time, params,
        {tid: [solver.Value(v) for v in sv] for tid, sv in s.items()},
        {tid: solver.Value(e) for tid, e in ends.items()})


def hint_from_events(net: dict, events: list[dict]) -> dict[int, list[int]]:
    """Entry time (minutes) per route resource from a completed trace."""
    out: dict[int, list[int]] = {int(tr["id"]): [] for tr in net["trains"]}
    for e in events:
        if e["ev"] in ("enter", "move"):
            out[int(e["train"])].append(int(e["t"]) // MIN)
    return out
