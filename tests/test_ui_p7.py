"""P7 (R12) results UI: shown values equal the stored files; read-only.

Runs ``ui/app.py`` headless with Streamlit's ``AppTest`` and checks, on every
view and every stored source the UI offers:

* every table shown equals the stored file's values (same rows, same columns,
  same values; dtypes may differ after display serialization);
* the plotted points are the stored values (fairness–efficiency plot, policy
  comparison);
* the "simulation, synthetic" label is shown;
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
VIEWS = ["Corridor replay", "Stored runs", "Delay and waiting", "Fairness against delay", "Policy comparisons",
         "Streaming pipeline"]


def _app(view: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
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


@pytest.mark.parametrize("view", VIEWS)
def test_read_only_and_labelled(view):
    at = _app(view)
    assert any(D.LABEL in c.value for c in at.caption), view
    for kind in ("button", "text_input", "text_area", "number_input", "chat_input", "file_uploader",
                 "download_button", "form_submit_button"):
        assert len(at.get(kind)) == 0, (view, kind)


def test_run_browser_equals_files():
    for label, path in D.available(D.RUN_FILES).items():
        at = _app("Stored runs")
        at.selectbox[0].set_value(label).run()
        _same(at.dataframe[0].value, pd.read_csv(path))
        assert at.metric[0].value == str(len(pd.read_csv(path)))


def test_run_browser_filter_is_a_row_subset():
    path = D.RUN_FILES["P6 observation faults (E5), test"]
    at = _app("Stored runs")
    at.selectbox[0].set_value("P6 observation faults (E5), test").run()
    at.multiselect[0].set_value(["fcfs|oracle|none"]).run()
    exp = pd.read_csv(path)
    _same(at.dataframe[0].value, exp[exp["policy"] == "fcfs|oracle|none"])


def test_summaries_and_plot_equal_files():
    for label, path in D.available(D.SUMMARY_FILES).items():
        df = pd.read_csv(path)
        at = _app("Fairness against delay")
        at.selectbox[0].set_value(label).run()
        keep = ["group", "runs"] + [c for m in ("total_delay_s", "starved_1200")
                                    for c in (m, f"{m}_ci95_lo", f"{m}_ci95_hi")]
        keep += [c for c in ("horizon", "deadlocks", "completion") if c in df]
        _same(at.dataframe[0].value, df[keep])
        pts = _chart_data(at)[0]
        assert _arr(pts["x"]) == df["total_delay_s"].tolist() and _arr(pts["y"]) == df["starved_1200"].tolist()

        at = _app("Delay and waiting")
        at.selectbox[0].set_value(label).run()
        shown = at.dataframe[0].value
        _same(shown, df[list(shown.columns)])


def test_comparisons_equal_files():
    for label, path in D.available(D.COMPARISON_FILES).items():
        df = pd.read_csv(path)
        at = _app("Policy comparisons")
        at.selectbox[0].set_value(label).run()
        _same(at.dataframe[0].value, df)
        assert _arr(_chart_data(at)[0]["x"]) == df["ratio"].tolist()


def test_time_station_shows_stored_train_records():
    at = _app("Corridor replay")
    folder = at.selectbox[0].value
    f = Path(at.selectbox[1].value) if not isinstance(at.selectbox[1].value, Path) else at.selectbox[1].value
    f = D.trace_files()[folder][0] if not f.is_absolute() else f
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        trains = [json.loads(x) for x in fh if '"rec":"train"' in x]
    _same(at.dataframe[0].value, pd.DataFrame(trains))
    assert at.metric[0].value == str(len(trains))


def test_streaming_view_equals_files():
    if not D.STREAM_FILES["runs"].exists():
        pytest.skip("E6 not run yet")
    at = _app("Streaming pipeline")
    _same(at.dataframe[0].value, pd.read_csv(D.STREAM_FILES["runs"]))
    if D.STREAM_FILES["load"].exists():
        _same(at.dataframe[1].value, pd.read_csv(D.STREAM_FILES["load"]))
    if D.STREAM_FILES["checks"].exists():
        ck = json.loads(D.STREAM_FILES["checks"].read_text(encoding="utf-8"))
        e6 = [m for m in at.metric if m.label == "E6 checks"]
        assert e6 and e6[0].value == ("pass" if ck["pass"] else "FAIL")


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
