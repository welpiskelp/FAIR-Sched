"""Plain network description shared by the simulator and the checker.

Both ``src.sim`` and ``src.sim_check`` parse this dict independently, so the
checker never depends on the simulator's internal representation.

Format (all times integer **seconds**, decision D5)::

    {
      "name": "Konkan",
      "rule": "min",                         # run-time rule used (D2)
      "stations": [["stn01", 3], ...],       # in line order, with capacity
      "section_capacity": [1, ...],          # section k joins stations k and k+1
      "trains": [
        {"id": 30001, "priority": 1,
         "stations": ["stn28", "stn27", ...],  # travel order
         "entry_s": 63900,                     # origin arrival (TTArr), s since start_time
         "halt_s": [0, 120, ...],              # min halt per station
         "run_s": [840, 780, ...]},            # enforced run time per section
        ...
      ],
      "excluded": [30051, ...]               # D1, listed, never simulated
    }

Section names are ``"<a>|<b>"`` with ``a`` before ``b`` in line order.

Restrictions (closures and capacity reductions, R5) are a separate list::

    [{"resource": "stn05" | "stn05|stn06", "start_s": 0, "end_s": 1800,
      "capacity": 0}]

A restriction lowers the capacity of the resource to ``capacity`` during
``[start_s, end_s)``; ``capacity == 0`` is a closure.
"""

from __future__ import annotations

from .itinerary import PRIMARY_RUN_TIME_RULE, Itineraries
from .loader import Corridor

SECONDS_PER_MINUTE = 60


def section_name(a: str, b: str) -> str:
    return f"{a}|{b}"


def network_from_itineraries(corridor: Corridor, itins: Itineraries,
                             rule: str = PRIMARY_RUN_TIME_RULE) -> dict:
    line = list(itins.line)
    pos = {s: i for i, s in enumerate(line)}
    st_cap = {s.name: s.capacity for s in corridor.stations}
    sec_cap = [0] * (len(line) - 1)
    for s in corridor.sections:
        sec_cap[min(pos[s.station1], pos[s.station2])] = s.capacity
    m = SECONDS_PER_MINUTE
    return {
        "name": corridor.name,
        "rule": rule,
        "stations": [[s, st_cap[s]] for s in line],
        "section_capacity": sec_cap,
        "trains": [{
            "id": t.train_id,
            "priority": t.priority,
            "stations": list(t.stations),
            "entry_s": t.origin_entry * m,
            "halt_s": [h * m for h in t.min_halt],
            "run_s": [r * m for r in t.run_times(rule)],
        } for t in itins.trains],
        "excluded": [e.train_id for e in itins.excluded],
    }


def build_network(name: str = "Konkan", perturbed: int | None = None,
                  rule: str = PRIMARY_RUN_TIME_RULE, **load_kwargs) -> dict:
    from .itinerary import build_itineraries
    from .loader import load_corridor
    corridor = load_corridor(name, perturbed=perturbed, **load_kwargs)
    net = network_from_itineraries(corridor, build_itineraries(corridor), rule)
    if perturbed is not None:
        net["name"] = f"{name}-pert{perturbed}"
    return net


def toy_network(stations: list[tuple[str, int]], section_capacity: list[int],
                trains: list[dict], name: str = "toy") -> dict:
    """Hand-built network for E1 cases. Train dicts as in the format above."""
    return {"name": name, "rule": "toy", "stations": [list(s) for s in stations],
            "section_capacity": list(section_capacity), "trains": trains, "excluded": []}
