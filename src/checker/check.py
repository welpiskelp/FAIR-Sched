"""Independent trace checker (R3).

Written separately from the simulator and the guard: this module imports
neither ``src.sim`` nor anything from it (enforced by a test). It reads only
the network description (``src/data/network.py`` format), the restrictions,
the headway, and the trace records (events plus the per-train summary), and
replays the movements on its own occupancy model.

Violation codes
---------------
``route``           a train enters anywhere but its origin, moves to anything
                    but the next resource on its route, or exits elsewhere
                    than its destination; or an event for an unknown train
``early_entry``     a train enters before its ``entry_s``
``min_time``        a train leaves a resource before its minimum stay
``time_order``      event times decrease
``section_exclusivity``  a section holds more trains than its capacity
``station_capacity``     a station holds more trains than its capacity
``closure``         a train enters a resource during a closure (capacity 0)
``headway``         a train enters a track released less than ``headway_s`` ago
                    (only checked when ``headway_s`` is given)
``summary``         the per-train summary is missing a train, or contradicts
                    the replayed events (unfinished trains must be listed)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

CODES = ("route", "early_entry", "min_time", "time_order", "section_exclusivity",
         "station_capacity", "closure", "headway", "summary")


@dataclass
class CheckReport:
    violations: list[dict] = field(default_factory=list)
    n_events: int = 0
    n_trains: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(v["code"] for v in self.violations).items()))

    def add(self, code: str, t, train, detail: str) -> None:
        self.violations.append({"code": code, "t": t, "train": train, "detail": detail})


def _expected_routes(net: dict) -> tuple[dict, dict, dict]:
    """Per train: list of (resource name, min stay); entry time. Capacities by name."""
    names = [s for s, _ in net["stations"]]
    pos = {s: i for i, s in enumerate(names)}
    cap = {s: int(c) for s, c in net["stations"]}
    for k in range(len(names) - 1):
        cap[f"{names[k]}|{names[k + 1]}"] = int(net["section_capacity"][k])
    routes, entry = {}, {}
    for tr in net["trains"]:
        seq = []
        sts = tr["stations"]
        for j, s in enumerate(sts):
            seq.append((s, int(tr["halt_s"][j])))
            if j + 1 < len(sts):
                a, b = sorted((sts[j], sts[j + 1]), key=pos.__getitem__)
                seq.append((f"{a}|{b}", int(tr["run_s"][j])))
        routes[int(tr["id"])] = seq
        entry[int(tr["id"])] = int(tr["entry_s"])
    return routes, entry, cap


def check_trace(net: dict, events: list[dict], trains: list[dict] | None = None,
                restrictions: list[dict] | None = None,
                headway_s: int | None = None) -> CheckReport:
    """Validate a final trace. ``events`` are the trace event records
    (``enter``/``move``/``exit``; other kinds are ignored), ``trains`` the
    per-train summary records."""
    routes, entry, cap = _expected_routes(net)
    restrictions = restrictions or []
    rep = CheckReport(n_trains=len(routes))

    def eff_cap(res: str, t: int) -> int:
        c = cap[res]
        for x in restrictions:
            if x["resource"] == res and x["start_s"] <= t < x["end_s"]:
                c = min(c, int(x["capacity"]))
        return c

    occupants: dict[str, set] = defaultdict(set)
    released: dict[str, list[int]] = defaultdict(list)
    where: dict[int, tuple[int, int]] = {}   # train -> (route position, time entered)
    exited: set[int] = set()
    last_t = None

    def enter(train: int, res: str, t: int) -> None:
        c = eff_cap(res, t)
        kind = "section_exclusivity" if "|" in res else "station_capacity"
        if c <= 0:
            rep.add("closure", t, train, f"entered {res} while closed")
        elif len(occupants[res]) >= c:
            rep.add(kind, t, train, f"entered {res} (capacity {c}) holding "
                                    f"{sorted(occupants[res])}")
        if headway_s and c > 0:
            recent = sum(1 for rt in released[res] if rt + headway_s > t)
            if len(occupants[res]) < c <= len(occupants[res]) + recent:
                rep.add("headway", t, train, f"entered {res} within {headway_s}s of a release")
        occupants[res].add(train)

    def leave(train: int, res: str, t: int) -> None:
        p, t_in = where[train]
        need = routes[train][p][1]
        if t - t_in < need:
            rep.add("min_time", t, train, f"left {res} after {t - t_in}s < {need}s")
        occupants[res].discard(train)
        released[res].append(t)

    for e in events:
        kind = e.get("ev")
        if kind not in ("enter", "move", "exit"):
            continue
        rep.n_events += 1
        t, train = int(e["t"]), int(e["train"])
        if last_t is not None and t < last_t:
            rep.add("time_order", t, train, f"event at {t} after {last_t}")
        last_t = t
        if train not in routes:
            rep.add("route", t, train, "unknown train")
            continue
        seq = routes[train]
        if kind == "enter":
            if train in where or train in exited:
                rep.add("route", t, train, "entered twice")
                continue
            if e["to"] != seq[0][0]:
                rep.add("route", t, train, f"entered {e['to']}, origin is {seq[0][0]}")
            if t < entry[train]:
                rep.add("early_entry", t, train, f"entered at {t} < {entry[train]}")
            where[train] = (0, t)
            enter(train, e["to"], t)
        elif kind == "move":
            if train not in where:
                rep.add("route", t, train, "moved before entering")
                continue
            p, _ = where[train]
            if e["from"] != seq[p][0]:
                rep.add("route", t, train, f"moved from {e['from']}, expected {seq[p][0]}")
            if p + 1 >= len(seq) or e["to"] != seq[p + 1][0]:
                nxt = seq[p + 1][0] if p + 1 < len(seq) else None
                rep.add("route", t, train, f"moved to {e['to']}, expected {nxt}")
            leave(train, e["from"], t)
            where[train] = (p + 1, t)
            enter(train, e["to"], t)
        else:  # exit
            if train not in where:
                rep.add("route", t, train, "exited before entering")
                continue
            p, _ = where[train]
            if p != len(seq) - 1 or e["from"] != seq[-1][0]:
                rep.add("route", t, train, f"exited from {e['from']}, destination {seq[-1][0]}")
            leave(train, e["from"], t)
            del where[train]
            exited.add(train)

    if trains is not None:
        listed = {int(x["train"]): x for x in trains}
        for tid in routes:
            if tid not in listed:
                rep.add("summary", None, tid, "train missing from the summary")
                continue
            status = listed[tid]["status"]
            truth = ("finished" if tid in exited else
                     "unfinished" if tid in where else "not_entered")
            if status != truth:
                rep.add("summary", None, tid, f"summary says {status}, events say {truth}")
    return rep


def check_trace_lines(net: dict, lines, restrictions=None, headway_s=None) -> CheckReport:
    """Check a JSON-lines trace (as written by the simulator) without importing it."""
    import json
    events, trains = [], []
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("rec") == "event":
            events.append(rec)
        elif rec.get("rec") == "train":
            trains.append(rec)
    return check_trace(net, events, trains, restrictions, headway_s)
