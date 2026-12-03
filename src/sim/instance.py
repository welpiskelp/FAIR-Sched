"""Simulator view of a network description (see ``src/data/network.py``).

Resources are integers along the line: station *i* is ``2*i`` and section *k*
(between stations *k* and *k+1*) is ``2*k + 1``. A train's route is the
alternating list of resources it occupies, from origin station to
destination station, with a minimum stay (seconds) on each.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainPlan:
    train_id: int
    priority: int
    direction: int                # +1 increasing station index, -1 decreasing
    route: tuple[int, ...]        # resources, origin station .. destination station
    min_stay: tuple[int, ...]     # seconds, same length as route
    entry_s: int                  # earliest time to enter the origin station


@dataclass(frozen=True)
class Restriction:
    resource: int
    start_s: int
    end_s: int
    capacity: int


@dataclass(frozen=True)
class SimInstance:
    name: str
    resource_names: tuple[str, ...]
    capacity: tuple[int, ...]
    trains: tuple[TrainPlan, ...]
    restrictions: tuple[Restriction, ...] = ()

    @property
    def n_resources(self) -> int:
        return len(self.capacity)

    @staticmethod
    def is_section(r: int) -> bool:
        return r % 2 == 1

    def effective_capacity(self, r: int, t: int) -> int:
        cap = self.capacity[r]
        for x in self.restrictions:
            if x.resource == r and x.start_s <= t < x.end_s:
                cap = min(cap, x.capacity)
        return cap

    def restriction_active(self, t: int) -> bool:
        return any(x.start_s <= t < x.end_s for x in self.restrictions)

    @classmethod
    def from_network(cls, net: dict, restrictions: list[dict] | None = None) -> "SimInstance":
        stations = [s for s, _ in net["stations"]]
        pos = {s: i for i, s in enumerate(stations)}
        names, caps = [], []
        for i, (s, c) in enumerate(net["stations"]):
            names.append(s)
            caps.append(int(c))
            if i < len(stations) - 1:
                names.append(f"{s}|{stations[i + 1]}")
                caps.append(int(net["section_capacity"][i]))
        rid = {n: r for r, n in enumerate(names)}

        trains = []
        for tr in net["trains"]:
            idx = [pos[s] for s in tr["stations"]]
            if len(idx) < 2:
                raise ValueError(f"train {tr['id']}: route needs at least two stations")
            d = idx[1] - idx[0]
            if d not in (1, -1) or any(b - a != d for a, b in zip(idx, idx[1:])):
                raise ValueError(f"train {tr['id']}: stations are not adjacent in one direction")
            if len(tr["halt_s"]) != len(idx) or len(tr["run_s"]) != len(idx) - 1:
                raise ValueError(f"train {tr['id']}: halt/run lengths do not match the route")
            route, stay = [], []
            for j, i in enumerate(idx):
                route.append(2 * i)
                stay.append(int(tr["halt_s"][j]))
                if j < len(idx) - 1:
                    route.append(2 * min(i, idx[j + 1]) + 1)
                    stay.append(int(tr["run_s"][j]))
            trains.append(TrainPlan(int(tr["id"]), int(tr.get("priority", 1)), d,
                                    tuple(route), tuple(stay), int(tr["entry_s"])))

        rs = tuple(Restriction(rid[x["resource"]], int(x["start_s"]), int(x["end_s"]),
                               int(x["capacity"])) for x in (restrictions or []))
        return cls(net["name"], tuple(names), tuple(caps), tuple(trains), rs)
