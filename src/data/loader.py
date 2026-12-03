"""Read-only loader for a corridor instance (R1).

Reads ``<name>.cnf`` and the station, section and timetable CSVs from
``data/<name>/``. Files are only ever opened for reading; nothing under
``data/`` is written. Times are converted to integer minutes since the
``.cnf`` ``start_time``.

The loader asserts the facts the rest of the project relies on:

* the counts in the ``.cnf`` match the CSVs;
* the columns the project does not model are constant
  (``ArrFlag``/``DepFlag`` == ``P``, ``Loop`` == 0, ``Secn`` == 0);
* every timestamp is a whole minute;
* ``TTHaltTime == TTDep - TTArr`` on every row.

Section capacities are *reported*, not asserted here; ``validate_konkan``
checks the Konkan-specific facts (all section capacities equal 1).
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"

TIME_FMT = "%Y-%m-%d %H:%M:%S"

TIMETABLE_COLUMNS = (
    "Station", "TTArrTime", "ArrFlag", "Loop", "TTDepTime", "DepFlag", "Secn",
    "TTHaltTime", "MinHaltTime", "TTRunTime", "MinRunTime", "TrainID",
    "Priority", "SubNetwork",
)

# Columns loaded but not modelled: each must hold a single constant value.
CONSTANT_COLUMNS = {"ArrFlag": "P", "DepFlag": "P", "Loop": "0", "Secn": "0"}


class DataValidationError(ValueError):
    """Raised when an input file breaks an assumption the project relies on."""


@dataclass(frozen=True)
class CorridorConfig:
    stations: int
    sections: int
    trains: int
    stations_file: str
    sections_file: str
    timetable_file: str
    start_time: datetime
    deadlock_patience: int
    raw: dict[str, str] = field(compare=False, repr=False)


@dataclass(frozen=True)
class Station:
    name: str
    capacity: int
    subnetwork: str


@dataclass(frozen=True)
class Section:
    station1: str
    station2: str
    capacity: int


@dataclass(frozen=True)
class TimetableRow:
    """One timetable record. Times are minutes since ``start_time``."""

    row_index: int          # 0-based position in the CSV (data rows only)
    station: str
    train_id: int
    priority: int
    arr: int                # TTArrTime
    dep: int                # TTDepTime
    tt_halt: int
    min_halt: int
    tt_run: int             # timetabled run time *from* this station to the next
    min_run: int
    subnetwork: str
    arr_time: datetime
    dep_time: datetime


@dataclass(frozen=True)
class Corridor:
    name: str
    config: CorridorConfig
    stations: tuple[Station, ...]       # in file order
    sections: tuple[Section, ...]       # in file order
    timetable: tuple[TimetableRow, ...]  # in file order
    timetable_path: Path
    files: tuple[Path, ...]             # every file read

    @property
    def train_ids(self) -> list[int]:
        """Train IDs in order of first appearance in the timetable."""
        seen: dict[int, None] = {}
        for r in self.timetable:
            seen.setdefault(r.train_id, None)
        return list(seen)

    def rows_by_train(self) -> dict[int, list[TimetableRow]]:
        out: dict[int, list[TimetableRow]] = {}
        for r in self.timetable:
            out.setdefault(r.train_id, []).append(r)
        return out

    def line_order(self) -> list[str]:
        """Stations ordered along the line (raises if the network branches)."""
        return line_order(self.sections)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

def parse_time(value: str) -> datetime:
    """Parse a timestamp defensively: trims and collapses internal whitespace.

    ``Konkan.cnf`` has ``start_time=2016-04-15  11:15:00 `` (two spaces and a
    trailing space).
    """
    cleaned = re.sub(r"\s+", " ", value.strip())
    return datetime.strptime(cleaned, TIME_FMT)


def parse_cnf(path: Path) -> CorridorConfig:
    raw: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for line in fh.read().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise DataValidationError(f"{path.name}: malformed line {line!r}")
            key, value = line.split("=", 1)
            raw[key.strip()] = value.strip()
    required = ("stations", "sections", "trains", "stations_file", "sections_file",
                "timetable_file", "start_time", "deadlock_patience")
    missing = [k for k in required if k not in raw]
    if missing:
        raise DataValidationError(f"{path.name}: missing keys {missing}")
    return CorridorConfig(
        stations=int(raw["stations"]),
        sections=int(raw["sections"]),
        trains=int(raw["trains"]),
        stations_file=raw["stations_file"],
        sections_file=raw["sections_file"],
        timetable_file=raw["timetable_file"],
        start_time=parse_time(raw["start_time"]),
        deadlock_patience=int(raw["deadlock_patience"]),
        raw=raw,
    )


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
        return list(reader.fieldnames or []), rows


def _minutes(t: datetime, start: datetime, where: str) -> int:
    seconds = (t - start).total_seconds()
    if seconds % 60:
        raise DataValidationError(f"{where}: {t} is not a whole minute")
    return int(seconds // 60)


def line_order(sections: tuple[Section, ...] | list[Section]) -> list[str]:
    """Order stations along a linear line built from the section list."""
    nxt: dict[str, str] = {}
    targets: set[str] = set()
    for s in sections:
        if s.station1 in nxt or s.station2 in targets:
            raise DataValidationError("network is not a single linear line (branching)")
        nxt[s.station1] = s.station2
        targets.add(s.station2)
    heads = set(nxt) - targets
    if len(heads) != 1:
        raise DataValidationError(f"expected one line head, found {sorted(heads)}")
    order = [heads.pop()]
    while order[-1] in nxt:
        order.append(nxt[order[-1]])
    if len(order) != len(sections) + 1:
        raise DataValidationError("sections do not form one connected line")
    return order


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_timetable(path: Path, start: datetime, check_constant_columns: bool = True
                   ) -> tuple[TimetableRow, ...]:
    header, raw_rows = _read_csv(path)
    if tuple(header) != TIMETABLE_COLUMNS:
        raise DataValidationError(f"{path.name}: unexpected columns {header}")
    rows: list[TimetableRow] = []
    for i, r in enumerate(raw_rows):
        where = f"{path.name} row {i + 2}"
        for col, expected in CONSTANT_COLUMNS.items():
            if check_constant_columns and r[col] != expected:
                raise DataValidationError(
                    f"{where}: column {col} is {r[col]!r}, expected constant {expected!r}")
        arr_t, dep_t = parse_time(r["TTArrTime"]), parse_time(r["TTDepTime"])
        arr, dep = _minutes(arr_t, start, where), _minutes(dep_t, start, where)
        tt_halt = int(r["TTHaltTime"])
        if dep - arr != tt_halt:
            raise DataValidationError(f"{where}: TTHaltTime {tt_halt} != dep - arr {dep - arr}")
        rows.append(TimetableRow(
            row_index=i, station=r["Station"], train_id=int(r["TrainID"]),
            priority=int(r["Priority"]), arr=arr, dep=dep, tt_halt=tt_halt,
            min_halt=int(r["MinHaltTime"]), tt_run=int(r["TTRunTime"]),
            min_run=int(r["MinRunTime"]), subnetwork=r["SubNetwork"],
            arr_time=arr_t, dep_time=dep_t,
        ))
    return tuple(rows)


def load_corridor(name: str = "Konkan", data_root: Path | str = DATA_ROOT,
                  perturbed: int | None = None, check_constant_columns: bool = True) -> Corridor:
    """Load a corridor read-only and validate it.

    ``perturbed=k`` loads ``perturbed_timetables/<name>-Timetable-<k>.csv``
    instead of the base timetable (decision D3: replication checks only).
    ``check_constant_columns=False`` is for test fixtures only (HYP-3's
    perturbed timetables use the ``Loop`` column); Konkan is always checked.
    """
    base = Path(data_root) / name
    cnf_path = base / f"{name}.cnf"
    cfg = parse_cnf(cnf_path)

    st_path, sc_path = base / cfg.stations_file, base / cfg.sections_file
    tt_path = (base / cfg.timetable_file if perturbed is None
               else base / "perturbed_timetables" / f"{name}-Timetable-{perturbed}.csv")

    _, st_rows = _read_csv(st_path)
    stations = tuple(Station(r["Station"], int(r["Capc"]), r.get("SubNetwork", ""))
                     for r in st_rows)
    _, sc_rows = _read_csv(sc_path)
    sections = tuple(Section(r["Station1"], r["Station2"], int(r["Capc"])) for r in sc_rows)
    timetable = load_timetable(tt_path, cfg.start_time, check_constant_columns)

    corridor = Corridor(name=name, config=cfg, stations=stations, sections=sections,
                        timetable=timetable, timetable_path=tt_path,
                        files=(cnf_path, st_path, sc_path, tt_path))
    _check_counts(corridor)
    _check_references(corridor)
    return corridor


def _check_counts(c: Corridor) -> None:
    n_trains = len(c.train_ids)
    got = (len(c.stations), len(c.sections), n_trains)
    want = (c.config.stations, c.config.sections, c.config.trains)
    if got != want:
        raise DataValidationError(
            f"{c.name}: .cnf counts (stations, sections, trains) {want} != CSV counts {got}")


def _check_references(c: Corridor) -> None:
    names = [s.name for s in c.stations]
    if len(set(names)) != len(names):
        raise DataValidationError(f"{c.name}: duplicate station names")
    known = set(names)
    for s in c.sections:
        if s.station1 not in known or s.station2 not in known:
            raise DataValidationError(f"{c.name}: section {s} references unknown station")
    for r in c.timetable:
        if r.station not in known:
            raise DataValidationError(f"{c.name}: timetable row {r.row_index} unknown station")


def validate_konkan(c: Corridor) -> None:
    """Konkan-specific facts relied on by the simulator (R2)."""
    bad = [s for s in c.sections if s.capacity != 1]
    if bad:
        raise DataValidationError(f"sections with capacity != 1: {bad}")
    c.line_order()  # raises if not a single linear line


# --------------------------------------------------------------------------- #
# Hashing (provenance / read-only check)
# --------------------------------------------------------------------------- #

def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_files(paths) -> dict[str, str]:
    """``{path relative to repo root: sha256}`` for the given files."""
    out = {}
    for p in sorted(Path(p) for p in paths):
        try:
            key = p.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            key = p.as_posix()
        out[key] = sha256_file(p)
    return out


def hash_data_dir(name: str = "Konkan", data_root: Path | str = DATA_ROOT) -> dict[str, str]:
    base = Path(data_root) / name
    return hash_files(p for p in base.rglob("*") if p.is_file())
