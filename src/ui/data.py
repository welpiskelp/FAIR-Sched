"""R12: read-only data layer of the results UI (P7).

Every function here **reads a stored file and returns its values unchanged**
(as a pandas DataFrame, or parsed JSON / trace events). Nothing is
recomputed: no metric, no statistic. Filtering and selecting rows and columns
is the only operation applied, and the UI tests check that what is shown
equals the file (``tests/test_ui_p7.py``).

Files that are not in the repository (``results/runs/`` is local-only) are
reported as missing, never rebuilt. Simulation, synthetic.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
LABEL = "Simulation, synthetic"

# run-level files: one row per stored run
RUN_FILES = {
    "P3 baselines, test": RES / "p3" / "runs.csv",
    "P5 fairness policies, test": RES / "p5" / "test_runs.csv",
    "P5b fairness RL v2, test": RES / "p5b" / "test_runs.csv",
    "P6 observation faults (E5), test": RES / "p6" / "test_runs.csv",
    "P7 streaming check (E6), validation": RES / "p7" / "e6_runs.csv",
}
# summaries with bootstrap CIs (one row per policy group)
SUMMARY_FILES = {
    "P5 fairness policies, test": RES / "p5" / "test_summary.csv",
    "P5b fairness RL v2, test": RES / "p5b" / "test_summary.csv",
    "P6 observation faults (E5), test": RES / "p6" / "test_summary.csv",
}
COMPARISON_FILES = {
    "P5 (G1) comparisons": RES / "p5" / "comparisons.csv",
    "P5b (G1 addendum) comparisons": RES / "p5b" / "comparisons.csv",
    "P6 (G2) primary: naive view vs oracle": RES / "p6" / "comparisons.csv",
    "P6 (G2) secondary: mitigation": RES / "p6" / "mitigation.csv",
}
# per-train tables (local only: results/runs is not in the repository)
TRAIN_TABLES = {
    "P5 fairness policies, test": RES / "runs" / "p5" / "test_tables.csv.gz",
    "P5b fairness RL v2, test": RES / "runs" / "p5" / "p5b_test_tables.csv.gz",
    "P6 observation faults (E5), test": RES / "runs" / "p6" / "test_tables.csv.gz",
}
TRAIN_COLUMNS = {"W_s": "total waiting W (s)", "max_spell_s": "longest waiting spell (s)"}
TAUS_S = (600, 1200, 1800)
STREAM_FILES = {"runs": RES / "p7" / "e6_runs.csv", "load": RES / "p7" / "e6_load.csv",
                "checks": RES / "p7" / "e6_checks.json"}
TRACE_DIRS = [RES / "p7" / "sample_traces", RES / "runs"]


def read_csv(path: Path) -> pd.DataFrame:
    """The stored file, values unchanged."""
    return pd.read_csv(path)


def available(files: dict[str, Path]) -> dict[str, Path]:
    return {k: p for k, p in files.items() if p.exists()}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ci_columns(df: pd.DataFrame) -> list[str]:
    """Metrics that have stored CI columns (``<m>_ci95_lo`` / ``<m>_ci95_hi``)."""
    return [c for c in df.columns if f"{c}_ci95_lo" in df.columns and f"{c}_ci95_hi" in df.columns]


# ------------------------------------------------------------------ traces
def trace_files() -> dict[str, list[Path]]:
    """{folder label: trace files}, for every stored trace folder present."""
    out: dict[str, list[Path]] = {}
    for base in TRACE_DIRS:
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.jsonl.gz")):
            out.setdefault(str(f.parent.relative_to(ROOT)).replace("\\", "/"), []).append(f)
    return out


def read_trace(path: Path) -> tuple[dict, list[dict], list[dict], dict]:
    """(header, events, train records, end record) of a stored trace."""
    header, events, trains, end = {}, [], [], {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            kind = rec.get("rec")
            if kind == "header":
                header = rec
            elif kind == "event":
                events.append(rec)
            elif kind == "train":
                trains.append(rec)
            elif kind == "end":
                end = rec
    return header, events, trains, end


_STN = re.compile(r"^stn(\d+)$")


def station_order(events: list[dict]) -> list[str]:
    """Stations named in the trace, in line order (``stnNN`` numbering)."""
    names = {r for e in events for r in (e.get("to"), e.get("from")) if r and _STN.match(r)}
    return sorted(names, key=lambda s: int(_STN.match(s).group(1)))


def time_station_points(events: list[dict]) -> pd.DataFrame:
    """One row per stored event that places a train at a station: when it
    enters a station (arrival), enters a section from a station (departure),
    or leaves the line. Rows are the stored events, not computed values."""
    rows = []
    for e in events:
        to, frm = e.get("to"), e.get("from")
        if e.get("ev") in ("enter", "move") and to and _STN.match(to):
            rows.append({"train": e["train"], "t_s": e["t"], "station": to, "event": "arrive" if e["ev"] == "move" else "enter"})
        elif e.get("ev") == "move" and frm and _STN.match(frm):
            rows.append({"train": e["train"], "t_s": e["t"], "station": frm, "event": "depart"})
        elif e.get("ev") == "exit" and frm and _STN.match(frm):
            rows.append({"train": e["train"], "t_s": e["t"], "station": frm, "event": "exit"})
    return pd.DataFrame(rows, columns=["train", "t_s", "station", "event"])


# ------------------------------------------------------------------ corridor replay
RUNNING, POLICY_HOLD, BLOCKED = "running", "held by dispatcher", "held, line blocked"


def station_x(resource: str | None, index: dict[str, int]) -> float | None:
    """Plot position of a resource: a station's index, or the midpoint of the
    two stations a section joins (``stnA|stnB``). None if unknown."""
    if not resource:
        return None
    if resource in index:
        return float(index[resource])
    a, _, b = resource.partition("|")
    if a in index and b in index:
        return (index[a] + index[b]) / 2
    return None


def _by_train(events: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for e in events:
        out.setdefault(e["train"], []).append(e)
    return out


def train_lanes(events: list[dict], index: dict[str, int]) -> dict[int, int]:
    """+1 for trains whose stored station events run towards higher station
    numbers, -1 otherwise (display lane only)."""
    lanes = {}
    for tr, evs in _by_train(events).items():
        xs = [index[r] for e in evs for r in (e.get("to"), e.get("from"), e.get("at")) if r in index]
        lanes[tr] = 1 if not xs or xs[-1] >= xs[0] else -1
    return lanes


def replay_positions(events: list[dict], step_s: int) -> pd.DataFrame:
    """Where each train is at every ``step_s`` of simulated time, read off its
    **latest stored event** at or before that time (nothing is interpolated or
    computed): enter/move place it on the event's ``to`` resource, a hold on its
    ``at`` resource, an exit takes it off the line. State: ``running`` unless
    that latest event is a hold; a hold the trace marks ``feasible`` (the
    train could have moved) is a dispatcher's choice, otherwise the line was
    blocked. Columns: frame_t, train, x, lane, state, resource, event, event_t, reason."""
    stations = station_order(events)
    index = {s: k for k, s in enumerate(stations)}
    lanes = train_lanes(events, index)
    per = {tr: [e for e in evs if e.get("ev") in ("enter", "move", "hold", "exit")]
           for tr, evs in _by_train(events).items()}
    t0 = min((e["t"] for e in events), default=0)
    t1 = max((e["t"] for e in events), default=0)
    start = (t0 // step_s) * step_s
    rows = []
    cursor = {tr: -1 for tr in per}
    for ft in range(start, t1 + step_s, step_s):
        for tr, evs in per.items():
            k = cursor[tr]
            while k + 1 < len(evs) and evs[k + 1]["t"] <= ft:
                k += 1
            cursor[tr] = k
            if k < 0:
                continue
            e = evs[k]
            if e["ev"] == "exit":
                continue
            res = e.get("at") if e["ev"] == "hold" else e.get("to")
            x = station_x(res, index)
            if x is None:
                continue
            state = RUNNING if e["ev"] != "hold" else (POLICY_HOLD if e.get("feasible") else BLOCKED)
            rows.append({"frame_t": ft, "train": tr, "x": x, "lane": lanes[tr], "state": state, "resource": res,
                         "event": e["ev"], "event_t": e["t"], "reason": e.get("reason", "")})
    return pd.DataFrame(rows, columns=["frame_t", "train", "x", "lane", "state", "resource", "event", "event_t",
                                       "reason"])


def dispatcher_holds(events: list[dict]) -> pd.DataFrame:
    """Stored hold events the trace marks ``feasible`` (the dispatcher chose to
    hold a train that could have moved), placed by station."""
    stations = station_order(events)
    index = {s: k for k, s in enumerate(stations)}
    rows = [{"train": e["train"], "t_s": e["t"], "x": station_x(e.get("at"), index), "resource": e.get("at")}
            for e in events if e.get("ev") == "hold" and e.get("feasible")]
    return pd.DataFrame([r for r in rows if r["x"] is not None], columns=["train", "t_s", "x", "resource"])
