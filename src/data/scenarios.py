"""Seeded scenario generator (R5, plan P2). See docs/definitions.md §6.

Every scenario perturbs the base network description with all four R5
disruption types:

1. **Release density.** Entry times are compressed towards the first entry:
   ``t0 + (entry - t0) * c``, with ``c ~ U(C_MIN, 1)``, rounded to the minute.
2. **Initial delays.** Each train is delayed with probability
   ``p ~ U(P_MIN, P_MAX)`` by ``Exp(mean DELAY_MEAN_MIN)`` minutes, rounded
   up, capped at ``DELAY_CAP_MIN``. Applied after compression.
3. **Station capacity reduction.** One station loses one track
   (``capacity - 1``, at least 1) for ``U{STN_DUR_MIN..STN_DUR_MAX}`` minutes.
4. **Section closure.** One section has capacity 0 for
   ``U{SEC_DUR_MIN..SEC_DUR_MAX}`` minutes.

A restriction window starts at the perturbed free-flow arrival of a randomly
chosen train at that location minus ``U{0..LEAD_MAX_MIN}`` minutes, so it
meets traffic. Priorities are never changed (all equal in Konkan).

**Splits.** The 59 stations and 58 sections are partitioned once, with
``POOL_SEED``, into disjoint train / validation / test location pools. A
scenario draws its two disruption locations from its split's pools only, and
its seed from its split's seed range. So test shares no disruption location
and no seed with train or validation.

Times in the scenario file are seconds (D5). Every scenario is labelled
``simulation, synthetic``.
"""

from __future__ import annotations

import copy
import math
import random

GENERATOR_VERSION = "1.0"
LABEL = "simulation, synthetic"

SPLITS = ("train", "val", "test")
N_SCENARIOS = {"train": 40, "val": 20, "test": 40}
SEED_BASE = {"train": 10_000, "val": 20_000, "test": 30_000}
POOL_SEED = 20261204
POOL_SHARE = {"train": 0.4, "val": 0.2, "test": 0.4}

C_MIN = 0.70
P_MIN, P_MAX = 0.10, 0.30
DELAY_MEAN_MIN, DELAY_CAP_MIN = 15, 90
STN_DUR_MIN, STN_DUR_MAX = 60, 240
SEC_DUR_MIN, SEC_DUR_MAX = 30, 120
LEAD_MAX_MIN = 30

PARAMS = {"C_MIN": C_MIN, "P_MIN": P_MIN, "P_MAX": P_MAX, "DELAY_MEAN_MIN": DELAY_MEAN_MIN,
          "DELAY_CAP_MIN": DELAY_CAP_MIN, "STN_DUR_MIN": STN_DUR_MIN,
          "STN_DUR_MAX": STN_DUR_MAX, "SEC_DUR_MIN": SEC_DUR_MIN, "SEC_DUR_MAX": SEC_DUR_MAX,
          "LEAD_MAX_MIN": LEAD_MAX_MIN, "POOL_SEED": POOL_SEED, "POOL_SHARE": POOL_SHARE,
          "SEED_BASE": SEED_BASE, "N_SCENARIOS": N_SCENARIOS}


def _sections(net: dict) -> list[str]:
    st = [s for s, _ in net["stations"]]
    return [f"{a}|{b}" for a, b in zip(st, st[1:])]


def _split_pool(items: list[str], rng: random.Random) -> dict[str, list[str]]:
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    n_train = round(n * POOL_SHARE["train"])
    n_val = round(n * POOL_SHARE["val"])
    return {"train": sorted(items[:n_train]), "val": sorted(items[n_train:n_train + n_val]),
            "test": sorted(items[n_train + n_val:])}


def location_pools(net: dict) -> dict[str, dict[str, list[str]]]:
    """Disjoint station and section pools per split (fixed by ``POOL_SEED``)."""
    rng = random.Random(POOL_SEED)
    stations = _split_pool([s for s, _ in net["stations"]], rng)
    sections = _split_pool(_sections(net), rng)
    return {sp: {"stations": stations[sp], "sections": sections[sp]} for sp in SPLITS}


def _arrivals(tr: dict, entry: int) -> dict[str, int]:
    """Free-flow arrival time at every resource of the route."""
    out, clock, st = {}, entry, tr["stations"]
    for j, s in enumerate(st):
        out[s] = clock
        clock += tr["halt_s"][j]
        if j < len(st) - 1:
            a, b = s, st[j + 1]
            out[f"{a}|{b}"] = out[f"{b}|{a}"] = clock
            clock += tr["run_s"][j]
    return out


def _window(rng: random.Random, net: dict, entry: dict[int, int], loc: str,
            dur_min: int) -> tuple[int, int]:
    users = sorted((int(tr["id"]), tr) for tr in net["trains"]
                   if loc in _arrivals(tr, 0))
    tid, tr = users[rng.randrange(len(users))]
    t_hit = _arrivals(tr, entry[tid])[loc]
    start = max(0, t_hit - 60 * rng.randint(0, LEAD_MAX_MIN))
    start -= start % 60
    return start, start + 60 * dur_min


def generate_scenario(net: dict, split: str, k: int,
                      pools: dict | None = None) -> dict:
    """Scenario ``k`` of ``split``. Deterministic in (net, split, k)."""
    pools = pools or location_pools(net)
    seed = SEED_BASE[split] + k
    rng = random.Random(seed)
    trains = sorted(net["trains"], key=lambda tr: int(tr["id"]))
    base = {int(tr["id"]): int(tr["entry_s"]) for tr in trains}
    t0 = min(base.values())

    c = rng.uniform(C_MIN, 1.0)
    compressed = {tid: t0 + 60 * round((e - t0) * c / 60) for tid, e in base.items()}

    p = rng.uniform(P_MIN, P_MAX)
    delay = {}
    for tid in sorted(base):
        if rng.random() < p:
            m = min(DELAY_CAP_MIN, max(1, math.ceil(rng.expovariate(1 / DELAY_MEAN_MIN))))
            delay[tid] = 60 * m
    entry = {tid: compressed[tid] + delay.get(tid, 0) for tid in base}

    caps = {s: int(cp) for s, cp in net["stations"]}
    stn = pools[split]["stations"][rng.randrange(len(pools[split]["stations"]))]
    s0, s1 = _window(rng, net, entry, stn, rng.randint(STN_DUR_MIN, STN_DUR_MAX))
    sec = pools[split]["sections"][rng.randrange(len(pools[split]["sections"]))]
    c0, c1 = _window(rng, net, entry, sec, rng.randint(SEC_DUR_MIN, SEC_DUR_MAX))

    return {
        "id": f"{split}-{k:03d}",
        "split": split,
        "seed": seed,
        "label": LABEL,
        "generator_version": GENERATOR_VERSION,
        "base": net["name"],
        "rule": net.get("rule"),
        "compression": round(c, 6),
        "delay_prob": round(p, 6),
        "initial_delay_s": {str(t): d for t, d in sorted(delay.items())},
        "entry_s": {str(t): e for t, e in sorted(entry.items())},
        "station_reduction": {"resource": stn, "from_capacity": caps[stn],
                              "capacity": max(1, caps[stn] - 1), "start_s": s0, "end_s": s1},
        "section_closure": {"resource": sec, "capacity": 0, "start_s": c0, "end_s": c1},
        "restrictions": [
            {"resource": stn, "capacity": max(1, caps[stn] - 1), "start_s": s0, "end_s": s1},
            {"resource": sec, "capacity": 0, "start_s": c0, "end_s": c1},
        ],
    }


def generate_all(net: dict) -> list[dict]:
    pools = location_pools(net)
    return [generate_scenario(net, sp, k, pools) for sp in SPLITS for k in range(N_SCENARIOS[sp])]


def apply_scenario(net: dict, scen: dict) -> tuple[dict, list[dict]]:
    """The scenario's network description (release times replaced) and its
    restrictions. The base description is not modified."""
    if scen["base"] != net["name"]:
        raise ValueError(f"scenario is for {scen['base']}, network is {net['name']}")
    out = copy.deepcopy(net)
    out["name"] = f"{net['name']}:{scen['id']}"
    for tr in out["trains"]:
        tr["entry_s"] = int(scen["entry_s"][str(tr["id"])])
    return out, [dict(x) for x in scen["restrictions"]]


def manifest(scenarios: list[dict], pools: dict) -> dict:
    """Split manifest with the leakage checks spelled out."""
    by = {sp: [s for s in scenarios if s["split"] == sp] for sp in SPLITS}
    locs = {sp: {s["station_reduction"]["resource"] for s in by[sp]}
            | {s["section_closure"]["resource"] for s in by[sp]} for sp in SPLITS}
    seeds = {sp: {s["seed"] for s in by[sp]} for sp in SPLITS}
    other = {"train", "val"}
    return {
        "label": LABEL,
        "generator_version": GENERATOR_VERSION,
        "params": PARAMS,
        "counts": {sp: len(by[sp]) for sp in SPLITS},
        "pools": pools,
        "scenarios": {sp: [s["id"] for s in by[sp]] for sp in SPLITS},
        "seeds": {sp: sorted(seeds[sp]) for sp in SPLITS},
        "locations_used": {sp: sorted(locs[sp]) for sp in SPLITS},
        "checks": {
            "pools_disjoint": all(
                not set(pools[a][kind]) & set(pools[b][kind])
                for kind in ("stations", "sections") for a in SPLITS for b in SPLITS if a < b),
            "test_locations_disjoint": not locs["test"] & set().union(*(locs[o] for o in other)),
            "test_seeds_disjoint": not seeds["test"] & set().union(*(seeds[o] for o in other)),
            "val_train_locations_disjoint": not locs["val"] & locs["train"],
            "n_test_at_least_30": len(by["test"]) >= 30,
            "n_total_at_least_60": len(scenarios) >= 60,
        },
    }
