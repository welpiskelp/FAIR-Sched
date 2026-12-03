"""Capacity-conflict counting for a desired (not necessarily feasible) schedule.

Used in P0 to measure how far the raw timetable, and the free-flow schedule
under the chosen run-time rule, are from being conflict-free. This is an
analysis tool, not the P1 checker.

Occupancy model (all intervals half-open ``[start, end)``, in minutes):

* section *k*: from departure at one end to arrival at the other;
* station: from arrival to departure. With ``min_station_hold=0`` a
  zero-halt pass-through is instantaneous and does not count; with
  ``min_station_hold=1`` every visit holds a slot for at least one minute
  (conservative variant).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .itinerary import PRIMARY_RUN_TIME_RULE, Itineraries


@dataclass(frozen=True)
class Interval:
    train_id: int
    direction: int
    start: int
    end: int


@dataclass(frozen=True)
class ResourceConflicts:
    excess_entries: int     # entries that push occupancy above capacity
    excess_minutes: int     # integral of max(0, occupancy - capacity)
    pairs: int              # overlapping train pairs (any overlap > 0)
    opposing_pairs: int     # of which the trains run in opposite directions
    peak: int               # maximum simultaneous occupancy


def resource_conflicts(intervals: list[Interval], capacity: int) -> ResourceConflicts:
    ivs = [iv for iv in intervals if iv.end > iv.start]
    events = sorted([(iv.start, 1) for iv in ivs] + [(iv.end, -1) for iv in ivs],
                    key=lambda e: (e[0], e[1]))  # exits before entries at equal times
    occ = peak = excess_entries = excess_minutes = 0
    last_t = None
    for t, delta in events:
        if last_t is not None and occ > capacity:
            excess_minutes += (occ - capacity) * (t - last_t)
        occ += delta
        last_t = t
        if delta > 0 and occ > capacity:
            excess_entries += 1
        peak = max(peak, occ)
    pairs = opposing = 0
    for a, b in combinations(ivs, 2):
        if a.start < b.end and b.start < a.end:
            pairs += 1
            opposing += a.direction != b.direction
    return ResourceConflicts(excess_entries, excess_minutes, pairs, opposing, peak)


def schedule_intervals(itins: Itineraries, schedule: str = "timetable",
                       rule: str = PRIMARY_RUN_TIME_RULE, min_station_hold: int = 0
                       ) -> tuple[dict[int, list[Interval]], dict[int, list[Interval]]]:
    """Section and station occupancy intervals, keyed by line index.

    ``schedule="timetable"`` uses the TT arrival/departure times;
    ``schedule="free_flow"`` uses each train alone on the line under ``rule``.
    """
    sec: dict[int, list[Interval]] = defaultdict(list)
    stn: dict[int, list[Interval]] = defaultdict(list)
    for it in itins.trains:
        if schedule == "timetable":
            arr, dep = it.tt_arr, it.tt_dep
        elif schedule == "free_flow":
            arr, dep = it.free_flow_schedule(rule)
        else:
            raise ValueError(schedule)
        for j, s in enumerate(it.station_idx):
            stn[s].append(Interval(it.train_id, it.direction, arr[j],
                                   max(dep[j], arr[j] + min_station_hold)))
        for j, k in enumerate(it.sections):
            sec[k].append(Interval(it.train_id, it.direction, dep[j], arr[j + 1]))
    return sec, stn


def capacity_maps(corridor, line) -> tuple[dict[int, int], dict[int, int]]:
    """(section capacity by section index, station capacity by line index)."""
    pos = {s: i for i, s in enumerate(line)}
    sec = {min(pos[s.station1], pos[s.station2]): s.capacity for s in corridor.sections}
    stn = {pos[s.name]: s.capacity for s in corridor.stations}
    return sec, stn


@dataclass(frozen=True)
class ConflictSummary:
    section_excess_entries: int
    section_excess_minutes: int
    section_pairs: int
    section_opposing_pairs: int
    sections_with_conflict: int
    station_excess_entries: int
    station_excess_minutes: int
    stations_with_conflict: int


def count_conflicts(itins: Itineraries, section_cap: dict[int, int], station_cap: dict[int, int],
                    schedule: str = "timetable", rule: str = PRIMARY_RUN_TIME_RULE,
                    min_station_hold: int = 0) -> tuple[ConflictSummary, dict, dict]:
    sec, stn = schedule_intervals(itins, schedule, rule, min_station_hold)
    sec_res = {k: resource_conflicts(v, section_cap[k]) for k, v in sorted(sec.items())}
    stn_res = {k: resource_conflicts(v, station_cap[k]) for k, v in sorted(stn.items())}
    summary = ConflictSummary(
        section_excess_entries=sum(r.excess_entries for r in sec_res.values()),
        section_excess_minutes=sum(r.excess_minutes for r in sec_res.values()),
        section_pairs=sum(r.pairs for r in sec_res.values()),
        section_opposing_pairs=sum(r.opposing_pairs for r in sec_res.values()),
        sections_with_conflict=sum(r.excess_entries > 0 for r in sec_res.values()),
        station_excess_entries=sum(r.excess_entries for r in stn_res.values()),
        station_excess_minutes=sum(r.excess_minutes for r in stn_res.values()),
        stations_with_conflict=sum(r.excess_entries > 0 for r in stn_res.values()),
    )
    return summary, sec_res, stn_res
