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
