"""R12: read-only data layer of the results UI (P7).

Every function here **reads a stored file and returns its values unchanged**
(as a pandas DataFrame, or parsed JSON / trace events). Nothing is
recomputed: no metric, no statistic. Filtering and selecting rows and columns
is the only operation applied, and the UI tests check that what is shown
equals the file (``tests/test_ui_p7.py``).

Files that are missing from a checkout are reported as missing, never
rebuilt. The plain-language names below only relabel stored groups for
display; they change no value. Simulation, synthetic.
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
DECISION_FILES = {"g0": RES / "p4" / "g0_decision.json", "g1": RES / "p5" / "g1_decision.json",
                  "g1b": RES / "p5b" / "g1b_decision.json", "g2": RES / "p6" / "g2_decision.json"}
# per-train tables
TRAIN_TABLES = {
    "P5 fairness policies, test": RES / "runs" / "p5" / "test_tables.csv.gz",
    "P5b fairness RL v2, test": RES / "runs" / "p5" / "p5b_test_tables.csv.gz",
    "P6 observation faults (E5), test": RES / "runs" / "p6" / "test_tables.csv.gz",
}
BASELINE_TRAIN_TABLE = RES / "runs" / "p4" / "train_tables.csv.gz"   # P3 baselines (config "study")
GROUP_FILES = {"P5 fairness policies, test": RES / "p5" / "test_groups.json",
               "P5b fairness RL v2, test": RES / "p5b" / "test_groups.json"}
TRAIN_COLUMNS = {"W_s": "total waiting W (s)", "max_spell_s": "longest waiting spell (s)"}
TAUS_S = (600, 1200, 1800)
STREAM_FILES = {"runs": RES / "p7" / "e6_runs.csv", "load": RES / "p7" / "e6_load.csv",
                "checks": RES / "p7" / "e6_checks.json"}
TRACE_DIRS = [RES / "p7" / "sample_traces", RES / "runs"]


# ------------------------------------------------------------------ plain-language labels (display only)
POLICY_NAMES = {
    "fcfs_entry_time": "First come, first served (FCFS)",
    "fcfs_train_id": "FCFS, ties broken by train number",
    "fcfs_random": "FCFS, ties broken at random",
    "mdf": "Most delayed first",
    "khadilkar_rl": "Khadilkar RL (Q-learning)",
    "ppo": "Delay-only RL (PPO)",
    "heur_t10": "Urgency rule (τ = 10 min)",
    "heur_t20": "Urgency rule (τ = 20 min)",
    "heur_t30": "Urgency rule (τ = 30 min)",
    "rl_t10": "Fairness RL (τ = 10 min)",
    "rl_t20": "Fairness RL (τ = 20 min)",
    "rl_t30": "Fairness RL (τ = 30 min)",
    "rl_t20_no_features": "Fairness RL without waiting inputs (ablation)",
    "rl_t20_no_penalty": "Fairness RL without starvation penalty (ablation)",
    "ppo_live": "Delay-only RL + no-stall rule (diagnostic)",
    "rl_t20_live": "Fairness RL + no-stall rule (diagnostic)",
    "v2_delay": "Delay-only RL v2 (starts as FCFS)",
    "v2_fair": "Fairness RL v2 (starts as FCFS)",
}
FAIRNESS_METHODS = {"heur_t10", "heur_t20", "heur_t30", "rl_t10", "rl_t20", "rl_t30", "rl_t20_no_features",
                    "rl_t20_no_penalty", "rl_t20_live", "v2_fair"}
SIDE_VARIANTS = {"rl_t20_no_features", "rl_t20_no_penalty", "ppo_live", "rl_t20_live", "fcfs_train_id",
                 "fcfs_random"}
P6_POLICY = {"fcfs": "FCFS", "r7": "Urgency rule", "rl": "Fairness RL v2", "age": "Age-aware RL"}
P6_MODE = {"oracle": "true positions", "naive": "trusts every message", "estimator": "with estimator"}
P6_LEVEL = {"none": "no faults", "lat30": "30 s late", "lat120": "120 s late", "loss5": "5% lost",
            "loss10": "10% lost", "reord10": "10% out of order", "reord20": "20% out of order",
            "dup10": "10% duplicated"}
FAULT_TYPES = [("latency", "Messages arrive late", ["lat30", "lat120"]),
               ("loss", "Messages get lost", ["loss5", "loss10"]),
               ("reorder", "Messages arrive out of order", ["reord10", "reord20"]),
               ("duplicates", "Messages arrive twice", ["dup10"])]
MEASURES = {
    "starved_600": "Share of trains starved (one wait > 10 min)",
    "starved_1200": "Share of trains starved (one wait > 20 min)",
    "starved_1800": "Share of trains starved (one wait > 30 min)",
    "total_delay_s": "Total delay per scenario",
    "mean_d": "Mean delay per section (s)",
    "gini_d": "Inequality of delay (Gini)",
    "completion": "Share of trains that finished",
}


def friendly(group: str) -> str:
    """Plain-language name of a stored policy group (display only)."""
    if group in POLICY_NAMES:
        return POLICY_NAMES[group]
    parts = str(group).split("|")
    if len(parts) == 3:
        p, m, lv = parts
        return f"{P6_POLICY.get(p, p)}, {P6_MODE.get(m, m)}, {P6_LEVEL.get(lv, lv)}"
    return str(group)


def train_rows_by_group(key: str) -> pd.DataFrame:
    """Stored per-train rows of the test split, with a ``group`` column naming
    the summary group each row belongs to (from the stored ``test_groups.json``;
    baselines from the P4 table, seeds pooled as in the summaries). Values are
    unchanged; rows of no group are dropped."""
    parts = []
    if BASELINE_TRAIN_TABLE.exists():
        b = pd.read_csv(BASELINE_TRAIN_TABLE)
        b = b[(b["config"] == "study") & (b["split"] == "test")].copy()
        b["group"] = b["policy"].astype(str).str.replace(r"_s\d+$", "", regex=True)
        parts.append(b)
    if key in TRAIN_TABLES and TRAIN_TABLES[key].exists() and GROUP_FILES[key].exists():
        member_of = {m: g for g, ms in read_json(GROUP_FILES[key]).items() for m in ms}
        t = pd.read_csv(TRAIN_TABLES[key])
        t["group"] = t["policy"].astype(str).map(member_of)
        parts.append(t[t["group"].notna()])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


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
