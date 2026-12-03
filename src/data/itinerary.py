"""Itinerary builder (R1).

Turns timetable rows into one :class:`Itinerary` per train: ordered stations
and sections, direction, number of sections, origin entry time and the
per-train minimum halt and run times.

Run-time rule (decision D2, see ``docs/data_validation.md``):

* ``"min"``     (a, primary)     enforce ``MinRunTime``;
* ``"min_tt"``  (b, sensitivity) enforce ``min(TTRunTime, MinRunTime)``;
* ``"tt"``      (c, not used)    enforce ``TTRunTime``.

``TTRunTime`` on row *i* is the timetabled run time *from* station *i* to
station *i+1* (verified: ``TTRunTime(i) == TTArr(i+1) - TTDep(i)`` on every
consecutive pair).

Exclusion policy (decision D1): trains with fewer than two timetable records
never move and are excluded from all metrics. They are returned separately
with a reason so they can be listed, never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from .loader import Corridor, DataValidationError, TimetableRow

RUN_TIME_RULES = ("min", "min_tt", "tt")
PRIMARY_RUN_TIME_RULE = "min"
SENSITIVITY_RUN_TIME_RULE = "min_tt"

UP, DOWN = +1, -1  # UP = increasing station index along the line order


def enforced_run_time(row: TimetableRow, rule: str = PRIMARY_RUN_TIME_RULE) -> int:
    if rule == "min":
        return row.min_run
    if rule == "min_tt":
        return min(row.tt_run, row.min_run)
    if rule == "tt":
        return row.tt_run
    raise ValueError(f"unknown run-time rule {rule!r}; expected one of {RUN_TIME_RULES}")


@dataclass(frozen=True)
class Itinerary:
    train_id: int
    priority: int
    direction: int                      # UP (+1) or DOWN (-1)
    stations: tuple[str, ...]           # in travel order
    station_idx: tuple[int, ...]        # positions along the line order
    sections: tuple[int, ...]           # section index k joins line stations k and k+1
    origin_entry: int                   # minutes since start_time (TTArr at origin)
    entry_hour: int                     # clock hour of TTArrTime at origin (R6)
    min_halt: tuple[int, ...]           # per station, len == len(stations)
    min_run: tuple[int, ...]            # per section, len == n_sections
    tt_arr: tuple[int, ...]             # desired times (minutes), per station
    tt_dep: tuple[int, ...]
    tt_run: tuple[int, ...]             # per section

    @property
    def n_sections(self) -> int:
        return len(self.sections)

    @property
    def direction_label(self) -> str:
        return "up" if self.direction == UP else "down"

    def run_times(self, rule: str = PRIMARY_RUN_TIME_RULE) -> tuple[int, ...]:
        if rule == "min":
            return self.min_run
        if rule == "min_tt":
            return tuple(min(t, m) for t, m in zip(self.tt_run, self.min_run))
        if rule == "tt":
            return self.tt_run
        raise ValueError(f"unknown run-time rule {rule!r}")

    def free_flow_schedule(self, rule: str = PRIMARY_RUN_TIME_RULE
                           ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """(arr, dep) per station for the train alone on the line.

        Enters the origin at ``origin_entry``, halts ``min_halt`` at every
        station (origin and destination included, as in the notebook) and
        runs the enforced run time on every section. Departure from the
        destination means leaving the system.
        """
        runs = self.run_times(rule)
        arr, dep = [], []
        clock = self.origin_entry
        for j, h in enumerate(self.min_halt):
            arr.append(clock)
            clock += h
            dep.append(clock)
            if j < len(runs):
                clock += runs[j]
        return tuple(arr), tuple(dep)


@dataclass(frozen=True)
class ExcludedTrain:
    train_id: int
    reason: str
    stations: tuple[str, ...]


@dataclass(frozen=True)
class Itineraries:
    line: tuple[str, ...]
    trains: tuple[Itinerary, ...]
    excluded: tuple[ExcludedTrain, ...]

    def by_id(self) -> dict[int, Itinerary]:
        return {t.train_id: t for t in self.trains}


def build_itineraries(corridor: Corridor) -> Itineraries:
    line = corridor.line_order()
    pos = {s: i for i, s in enumerate(line)}
    trains, excluded = [], []

    for tid, rows in corridor.rows_by_train().items():
        names = tuple(r.station for r in rows)
        if len(rows) < 2:
            excluded.append(ExcludedTrain(tid, "single record: never moves (D1)", names))
            continue
        idx = [pos[s] for s in names]
        step = idx[1] - idx[0]
        if step not in (UP, DOWN) or any(b - a != step for a, b in zip(idx, idx[1:])):
            raise DataValidationError(
                f"train {tid}: route is not a run of adjacent stations in one direction")
        if len({r.priority for r in rows}) != 1:
            raise DataValidationError(f"train {tid}: priority changes along the route")
        for a, b in zip(rows, rows[1:]):
            if b.arr < a.dep:
                raise DataValidationError(f"train {tid}: arrives at {b.station} before leaving {a.station}")

        origin = rows[0]
        trains.append(Itinerary(
            train_id=tid,
            priority=origin.priority,
            direction=step,
            stations=names,
            station_idx=tuple(idx),
            sections=tuple(min(a, b) for a, b in zip(idx, idx[1:])),
            origin_entry=origin.arr,
            entry_hour=origin.arr_time.hour,
            min_halt=tuple(r.min_halt for r in rows),
            min_run=tuple(r.min_run for r in rows[:-1]),
            tt_arr=tuple(r.arr for r in rows),
            tt_dep=tuple(r.dep for r in rows),
            tt_run=tuple(r.tt_run for r in rows[:-1]),
        ))
    return Itineraries(line=tuple(line), trains=tuple(trains), excluded=tuple(excluded))
