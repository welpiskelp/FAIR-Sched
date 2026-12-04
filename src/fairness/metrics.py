"""Frozen metric definitions (requirements §4, plan P2). See docs/definitions.md.

Version ``DEFINITIONS_VERSION``. Changing anything here after the freeze
needs a dated entry in the Deviations list of ``project_plan.md``.

Inputs are the plain network description (``src/data/network.py`` format,
already carrying the scenario's release times) and a trace: the event
records, the per-train summary records and the run's end time. Nothing here
imports the simulator, so the metrics apply to any trace in the P1 schema
(simulated policies or the CP-SAT reference schedule).

Units: seconds. ``d_i`` is in seconds per section.

Definitions (short form; the doc has the full text)
----------------------------------------------------
* ``F_i`` free-flow time: sum of the minimum stays on the route (minimum halt
  at every station, origin and destination included, plus the rule-D2 run
  time on every section). The train alone on the line takes exactly this.
* travel time: ``exit_s - entry_s``, from the scenario release time to
  leaving the destination.
* delay: ``travel - F_i``. For a train that did not finish, the delay
  accrued by ``t_end`` (elapsed time minus the minimum stays it has
  completed), plus ``penalty_s`` (D8, set in P3), and ``censored = True``.
* ``d_i = delay / sections traversed``.
* hold interval: from a ``hold`` event of train *i* to its next event
  (hold, enter, move or exit), or to ``t_end`` if there is none. In a P1
  trace, delay = sum of hold intervals exactly (tested).
* ``W_i`` waiting: the hold intervals not caused by a disruption, split into
  ``policy`` (the train was feasible and the policy held it), ``physical``
  (section occupied, station full, headway) and ``reservation`` (D4
  deadlock avoidance: slot reservation and the gridlock check).
  A hold is a ``disruption`` hold if the reason is ``closed`` or if the
  resource that blocked it is under an active restriction.
* waiting spell: the consecutive holds of one train between two movements.
  Its length is the ``W`` it contains.
* denial (D6): a hold with ``feasible_at_start``: the train was ready and
  guard-feasible in that epoch and was not moved.
* starvation: a waiting spell longer than ``tau_s``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

DEFINITIONS_VERSION = "1.1"   # 1.1: adds the D4 gridlock hold reason (P2 deviation)

POLICY, PHYSICAL, RESERVATION, DISRUPTION = "policy", "physical", "reservation", "disruption"
_REASON_KIND = {
    "policy_hold": POLICY,
    "section_occupied": PHYSICAL,
    "station_full": PHYSICAL,
    "headway": PHYSICAL,
    "reserved_slot": RESERVATION,
    "no_slot_beyond": RESERVATION,
    "gridlock": RESERVATION,            # D4 as revised in P2: deadlock avoidance
    "closed": DISRUPTION,
}


# ----------------------------------------------------------------- network
def route_names(tr: dict) -> list[str]:
    """Resource names of a train's route, origin station to destination."""
    st, out = tr["stations"], []
    for j, s in enumerate(st):
        out.append(s)
        if j < len(st) - 1:
            out.append(f"{s}|{st[j + 1]}")
    return out


def _section_names(net: dict) -> dict[frozenset, str]:
    st = [s for s, _ in net["stations"]]
    return {frozenset((a, b)): f"{a}|{b}" for a, b in zip(st, st[1:])}


def _routes(net: dict) -> dict[int, tuple[list[str], list[int]]]:
    """Per train: route with canonical section names (lower line position
    first), and the minimum stay per resource."""
    canon = _section_names(net)
    out = {}
    for tr in net["trains"]:
        names, stays, st = [], [], tr["stations"]
        for j, s in enumerate(st):
            names.append(s)
            stays.append(int(tr["halt_s"][j]))
            if j < len(st) - 1:
                names.append(canon[frozenset((s, st[j + 1]))])
                stays.append(int(tr["run_s"][j]))
        out[int(tr["id"])] = (names, stays)
    return out


def free_flow_s(tr: dict) -> int:
    """``F_i`` in seconds (closed form): all minimum halts plus all run times."""
    return int(sum(tr["halt_s"]) + sum(tr["run_s"]))


def free_flow_table(net: dict) -> dict[int, int]:
    return {int(tr["id"]): free_flow_s(tr) for tr in net["trains"]}


def direction(net: dict, tr: dict) -> str:
    pos = {s: i for i, (s, _) in enumerate(net["stations"])}
    return "up" if pos[tr["stations"][1]] > pos[tr["stations"][0]] else "down"


# --------------------------------------------------------------- per train
@dataclass
class TrainMetrics:
    train: int
    direction: str
    n_sections: int
    entry_s: int
    status: str            # finished / unfinished / not_entered
    censored: bool
    exit_s: int | None
    free_flow_s: int
    travel_s: int          # finished: exit - entry; otherwise t_end - entry
    delay_s: int           # includes penalty_s when censored
    d: float               # delay_s / n_sections, seconds per section
    W_s: int               # waiting = policy + physical + reservation
    W_policy_s: int
    W_physical_s: int
    W_reservation_s: int
    W_disruption_s: int    # not part of W
    n_spells: int
    max_spell_s: int       # longest waiting spell (W inside it)
    denials: int
    max_spell_denials: int
    starved: bool          # max_spell_s > tau_s


def _restricted(restrictions: list[dict], res: str | None, t: int) -> bool:
    if res is None:
        return False
    return any(x["resource"] == res and x["start_s"] <= t < x["end_s"] for x in restrictions)


def train_metrics(net: dict, events: list[dict], trains: list[dict], t_end: int,
                  tau_s: int, restrictions: list[dict] | None = None,
                  penalty_s: int = 0, spells_out: dict | None = None) -> list[TrainMetrics]:
    """Per-train metrics for every train of ``net`` (unfinished ones included).

    If ``spells_out`` is a dict, it is filled with ``{train: [(W_s, denials), ...]}``,
    one entry per waiting spell in order (the spells behind ``max_spell_s`` and
    ``max_spell_denials``). Added in P4 for starvation attribution; it changes
    no definition and no returned value."""
    restrictions = restrictions or []
    routes = _routes(net)
    summary = {int(x["train"]): x for x in trains}
    per_train: dict[int, list[dict]] = {tid: [] for tid in routes}
    for e in events:
        if e.get("ev") in ("enter", "move", "exit", "hold") and int(e["train"]) in per_train:
            per_train[int(e["train"])].append(e)

    out = []
    for tr in net["trains"]:
        tid = int(tr["id"])
        names, stays = routes[tid]
        evs = per_train[tid]
        entry = int(tr["entry_s"])
        n_sec = len(tr["stations"]) - 1
        F = free_flow_s(tr)
        rec = summary.get(tid)
        if rec is None:
            raise ValueError(f"train {tid} is missing from the per-train summary")
        status = rec["status"]

        # Delay: finished trains from the summary; others accrued by t_end.
        if status == "finished":
            exit_s = int(rec["exited_s"])
            travel = exit_s - entry
            delay = travel - F
            censored = False
        else:
            exit_s = None
            travel = t_end - entry
            pos, t_in = -1, None
            for e in evs:
                if e["ev"] in ("enter", "move"):
                    pos, t_in = pos + 1, int(e["t"])
            done = 0 if pos < 0 else sum(stays[:pos]) + min(stays[pos], t_end - t_in)
            delay = max(0, travel - done) + penalty_s
            censored = True

        # Waiting, spells and denials from the hold intervals.
        W = {POLICY: 0, PHYSICAL: 0, RESERVATION: 0, DISRUPTION: 0}
        pos, spell_W, spell_den, spells = -1, 0, 0, []
        in_spell, denials = False, 0
        for k, e in enumerate(evs):
            if e["ev"] in ("enter", "move", "exit"):
                if in_spell:
                    spells.append((spell_W, spell_den))
                in_spell, spell_W, spell_den = False, 0, 0
                if e["ev"] != "exit":
                    pos += 1
                continue
            t = int(e["t"])
            nxt = int(evs[k + 1]["t"]) if k + 1 < len(evs) else max(t_end, t)
            dur = nxt - t
            kind = _REASON_KIND.get(e["reason"])
            if kind is None:
                raise ValueError(f"train {tid}: unknown hold reason {e['reason']!r}")
            if kind != POLICY and kind != DISRUPTION:
                blocking = names[pos + 1] if pos + 1 < len(names) else None
                beyond = names[pos + 2] if pos + 2 < len(names) else None
                if (_restricted(restrictions, blocking, t)
                        or (e["reason"] == "no_slot_beyond" and _restricted(restrictions, beyond, t))):
                    kind = DISRUPTION
            W[kind] += dur
            in_spell = True
            if kind != DISRUPTION:
                spell_W += dur
            if e.get("feasible_at_start"):
                denials += 1
                spell_den += 1
        if in_spell:
            spells.append((spell_W, spell_den))

        if spells_out is not None:
            spells_out[tid] = list(spells)
        w_total = W[POLICY] + W[PHYSICAL] + W[RESERVATION]
        max_spell = max((s for s, _ in spells), default=0)
        out.append(TrainMetrics(
            train=tid, direction=direction(net, tr), n_sections=n_sec, entry_s=entry,
            status=status, censored=censored, exit_s=exit_s, free_flow_s=F, travel_s=travel,
            delay_s=delay, d=delay / n_sec, W_s=w_total, W_policy_s=W[POLICY],
            W_physical_s=W[PHYSICAL], W_reservation_s=W[RESERVATION],
            W_disruption_s=W[DISRUPTION], n_spells=len(spells), max_spell_s=max_spell,
            denials=denials, max_spell_denials=max((d for _, d in spells), default=0),
            starved=max_spell > tau_s))
    return out


# ------------------------------------------------------------------ summary
def gini(xs: list[float]) -> float:
    """Gini coefficient (mean absolute difference / twice the mean). 0 if all zero."""
    n = len(xs)
    if n == 0:
        return float("nan")
    s = sorted(xs)
    total = sum(s)
    if total == 0:
        return 0.0
    # sum_i (2i - n - 1) x_(i), i = 1..n
    return sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(s)) / (n * total)


def percentile(xs: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy's default method), q in [0, 100]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    h = (len(s) - 1) * q / 100.0
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(tm: list[TrainMetrics], tau_s: int, status: str | None = None,
              checker_violations: int | None = None) -> dict:
    """Run-level metrics (requirements §6 metric list) over all trains of the run."""
    n = len(tm)
    d = [x.d for x in tm]
    up = [x.d for x in tm if x.direction == "up"]
    down = [x.d for x in tm if x.direction == "down"]
    k = max(1, math.ceil(n / 10))
    worst = sorted(d, reverse=True)[:k]
    fin = sum(1 for x in tm if x.status == "finished")
    return {
        "definitions_version": DEFINITIONS_VERSION,
        "tau_s": tau_s,
        "n_trains": n,
        "n_finished": fin,
        "n_censored": n - fin,
        "completion_rate": fin / n if n else float("nan"),
        "status": status,
        "deadlock": status == "deadlock" if status is not None else None,
        "checker_violations": checker_violations,
        "total_delay_s": sum(x.delay_s for x in tm),
        "mean_delay_s": _mean(x.delay_s for x in tm),
        "mean_d": _mean(d),
        "p95_d": percentile(d, 95),
        "max_d": max(d) if d else float("nan"),
        "gini_d": gini(d),
        "direction_gap_d": _mean(up) - _mean(down),
        "worst_decile_mean_d": _mean(worst),
        "max_W_s": max((x.W_s for x in tm), default=0),
        "mean_W_s": _mean(x.W_s for x in tm),
        "frac_W_gt_tau": _mean(1.0 if x.W_s > tau_s else 0.0 for x in tm),
        "frac_starved": _mean(1.0 if x.starved else 0.0 for x in tm),
        "max_spell_s": max((x.max_spell_s for x in tm), default=0),
        "total_denials": sum(x.denials for x in tm),
        "max_consecutive_denials": max((x.max_spell_denials for x in tm), default=0),
        "W_policy_s": sum(x.W_policy_s for x in tm),
        "W_physical_s": sum(x.W_physical_s for x in tm),
        "W_reservation_s": sum(x.W_reservation_s for x in tm),
        "W_disruption_s": sum(x.W_disruption_s for x in tm),
    }


def metrics_from_result(net: dict, result, tau_s: int, restrictions=None,
                        penalty_s: int = 0) -> tuple[list[TrainMetrics], dict]:
    """Convenience: per-train metrics and summary from a ``SimResult``-like
    object (``events``, ``trains``, ``t_end``, ``status``)."""
    tm = train_metrics(net, result.events, result.trains, result.t_end, tau_s,
                       restrictions, penalty_s)
    return tm, summarize(tm, tau_s, status=result.status)


def as_rows(tm: list[TrainMetrics]) -> list[dict]:
    return [asdict(x) for x in tm]
