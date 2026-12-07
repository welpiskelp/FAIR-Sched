"""P7 (R12) results UI: shown values equal the stored files; read-only.

Runs ``ui/app.py`` headless with Streamlit's ``AppTest`` and checks, on every
page and every stored source the UI offers:

* every raw table shown equals the stored file's values (same rows, same
  columns, same values; dtypes may differ after display serialization);
* plotted points are the stored values (only display units change: seconds
  shown as hours), and a plain-language "change" is the stored ratio − 1;
* the "simulation, synthetic" label is shown on every page;
* there are no buttons, text inputs or other controls that could act on
  anything (filters only).
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.ui import data as D  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
VIEWS = ["Overview", "Watch a run", "Fairness vs delay", "Unreliable data", "Live streaming", "Raw data"]


def _app(view: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    at.sidebar.radio[0].set_value(view).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _same(shown: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(shown.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=True)


def _arr(v):
    """Plotly figure arrays may be serialized as typed base64 arrays."""
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"])).tolist()
    return list(v)


def _chart_data(at: AppTest, k: int = 0) -> list[dict]:
    return json.loads(at.get("plotly_chart")[k].proto.spec)["data"]


def _points(at: AppTest, k: int = 0) -> dict[str, tuple[float, float]]:
    """{hover label or y label: (x, y)} over the scatter traces of chart k."""
    out = {}
    for tr in _chart_data(at, k):
        if tr.get("type", "scatter") != "scatter":
            continue
        xs, ys = _arr(tr.get("x", [])), _arr(tr.get("y", []))
        names = tr.get("hovertext") or tr.get("text") or ys
        for n, x, y in zip(names, xs, ys):
            out[str(n)] = (x, y)
    return out


@pytest.mark.parametrize("view", VIEWS)
def test_read_only_and_labelled(view):
    at = _app(view)
    assert any(D.LABEL in c.value for c in at.caption), view
    for kind in ("button", "text_input", "text_area", "number_input", "chat_input", "file_uploader",
                 "download_button", "form_submit_button"):
        assert len(at.get(kind)) == 0, (view, kind)


def test_raw_data_equals_files():
    kinds = {"Every run": D.RUN_FILES, "Averages with 95% intervals": D.SUMMARY_FILES,
             "Statistical comparisons": D.COMPARISON_FILES}
    for kind, files in kinds.items():
        for label, path in D.available(files).items():
            at = _app("Raw data")
            at.main.radio[0].set_value(kind).run()
            at.selectbox[0].set_value(label).run()
            _same(at.dataframe[0].value, pd.read_csv(path))
            assert at.metric[0].value == str(len(pd.read_csv(path)))


def test_raw_data_filter_is_a_row_subset():
    path = D.RUN_FILES["P6 observation faults (E5), test"]
    at = _app("Raw data")
    at.selectbox[0].set_value("P6 observation faults (E5), test").run()
    at.multiselect[0].set_value(["fcfs|oracle|none"]).run()
    exp = pd.read_csv(path)
    _same(at.dataframe[0].value, exp[exp["policy"] == "fcfs|oracle|none"])


def test_overview_points_are_stored_values():
    a = pd.read_csv(D.SUMMARY_FILES["P5 fairness policies, test"]).set_index("group")
    b = pd.read_csv(D.SUMMARY_FILES["P5b fairness RL v2, test"]).set_index("group")
    stored = pd.concat([a.loc[["fcfs_entry_time", "mdf", "khadilkar_rl", "ppo", "heur_t20", "rl_t20"]],
                        b.loc[["v2_fair"]]])
    at = _app("Overview")
    starved, delay = _points(at, 0), _points(at, 1)
    assert len(starved) == len(stored) == len(delay)
    for g, r in stored.iterrows():
        assert starved[D.friendly(g)][0] == r["starved_1200"]
        assert delay[D.friendly(g)][0] == pytest.approx(r["total_delay_s"] / 3600, rel=1e-12)


@pytest.mark.parametrize("label", ["P5 fairness policies, test", "P5b fairness RL v2, test"])
def test_fairness_plot_and_change_table_from_files(label):
    df = pd.read_csv(D.SUMMARY_FILES[label])
    at = _app("Fairness vs delay")
    at.selectbox[0].set_value(label).run()
    at.toggle[0].set_value(True).run()                       # all groups
    pts = _points(at, 0)
    assert len(pts) == len(df)
    for r in df.itertuples():
        x, y = pts[D.friendly(r.group)]
        assert x == pytest.approx(r.total_delay_s / 3600, rel=1e-12) and y == r.starved_1200
    cmp_file = D.COMPARISON_FILES["P5 (G1) comparisons" if label.startswith("P5 ") else
                                  "P5b (G1 addendum) comparisons"]
    cmp = pd.read_csv(cmp_file)
    cmp = cmp[(cmp["reference"] == "fcfs_entry_time") & cmp["metric"].isin(["starved_1200", "total_delay_s"])]
    shown = at.dataframe[0].value
    assert len(shown) == len(cmp)
    assert shown["Change vs FCFS"].tolist() == [f"{(x - 1) * 100:+.1f}%" for x in cmp["ratio"]]
    assert shown["Clear difference?"].tolist() == ["yes" if p < 0.05 else "no" for p in cmp["holm_p"]]


def test_train_rows_by_group_keep_stored_values():
    rows = D.train_rows_by_group("P5 fairness policies, test")
    src = pd.read_csv(D.TRAIN_TABLES["P5 fairness policies, test"])
    groups = json.loads(D.GROUP_FILES["P5 fairness policies, test"].read_text(encoding="utf-8"))
    sub = rows[rows["group"] == "heur_t20"]
    exp = src[src["policy"].isin(groups["heur_t20"])]
    assert sub["max_spell_s"].tolist() == exp["max_spell_s"].tolist()
    base = pd.read_csv(D.BASELINE_TRAIN_TABLE)
    exp = base[(base["config"] == "study") & (base["split"] == "test") & (base["policy"] == "fcfs_entry_time")]
    assert rows[rows["group"] == "fcfs_entry_time"]["max_spell_s"].tolist() == exp["max_spell_s"].tolist()


def test_unreliable_data_from_files():
    summ = pd.read_csv(D.SUMMARY_FILES["P6 observation faults (E5), test"]).set_index("group")
    at = _app("Unreliable data")
    data = _chart_data(at, 0)
    fcfs_lat = [tr for tr in data if tr.get("name") == "FCFS" and tr.get("xaxis", "x") == "x"][0]
    keys = ["fcfs|oracle|none", "fcfs|naive|lat30", "fcfs|naive|lat120"]
    assert _arr(fcfs_lat["y"]) == summ.loc[keys, "starved_1200"].tolist()
    cmp = pd.read_csv(D.COMPARISON_FILES["P6 (G2) primary: naive view vs oracle"])
    shown = at.dataframe[0].value
    assert len(shown) == len(cmp)
    assert shown["Change in share starved"].tolist() == [f"{(x - 1) * 100:+.1f}%" for x in cmp["ratio"]]
    assert shown["Counts as harm (≥ +10%)?"].tolist() == ["yes" if h else "no" for h in cmp["harm"]]


def test_watch_a_run_shows_stored_train_records():
    at = _app("Watch a run")
    folder = at.selectbox[0].value
    f = at.selectbox[1].value
    f = Path(f) if not isinstance(f, Path) else f
    f = D.trace_files()[folder][0] if not f.is_absolute() else f
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        trains = [json.loads(x) for x in fh if '"rec":"train"' in x]
    _same(at.dataframe[0].value, pd.DataFrame(trains))
    assert at.metric[0].value == str(len(trains))


def test_streaming_view_equals_files():
    if not D.STREAM_FILES["checks"].exists():
        pytest.skip("E6 not run yet")
    at = _app("Live streaming")
    ck = json.loads(D.STREAM_FILES["checks"].read_text(encoding="utf-8"))
    e6 = [m for m in at.metric if m.label == "E6 checks"]
    assert e6 and e6[0].value == ("pass" if ck["pass"] else "FAIL")
    for label, path in (("E6 streamed runs", D.STREAM_FILES["runs"]), ("E6 load test", D.STREAM_FILES["load"])):
        if path.exists():
            at = _app("Raw data")
            at.main.radio[0].set_value("Streaming check (E6)").run()
            at.selectbox[0].set_value(label).run()
            _same(at.dataframe[0].value, pd.read_csv(path))


def test_replay_positions_come_from_latest_stored_event():
    """Each replay marker is the train's latest stored event at the frame time."""
    folders = D.trace_files()
    if not folders:
        pytest.skip("no stored trace")
    f = next(iter(folders.values()))[0]
    _, events, _, _ = D.read_trace(f)
    pos = D.replay_positions(events, 600)
    per = {}
    for e in events:
        if e.get("ev") in ("enter", "move", "hold", "exit"):
            per.setdefault(e["train"], []).append(e)
    for r in pos.sample(min(400, len(pos)), random_state=0).itertuples():
        latest = [e for e in per[r.train] if e["t"] <= r.frame_t][-1]
        assert (latest["ev"], latest["t"]) == (r.event, r.event_t) and latest["ev"] != "exit"
        assert r.resource == (latest.get("at") if latest["ev"] == "hold" else latest.get("to"))
        assert (r.state == D.POLICY_HOLD) == (latest["ev"] == "hold" and bool(latest.get("feasible")))


def test_trace_points_are_stored_events():
    """The diagram draws stored events only: every point is an event's own time."""
    folders = D.trace_files()
    if not folders:
        pytest.skip("no stored trace")
    f = next(iter(folders.values()))[0]
    _, events, _, _ = D.read_trace(f)
    pts = D.time_station_points(events)
    times = {(e["train"], e["t"]) for e in events}
    assert len(pts) > 0 and all((r.train, r.t_s) in times for r in pts.itertuples())
