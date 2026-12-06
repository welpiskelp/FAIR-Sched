"""FAIR-Rail results UI (R12, P7): read-only views over stored result files.

    streamlit run ui/app.py

Every number shown is read from a stored file (``src/ui/data.py``); nothing is
recomputed. No live-operation controls: filters only. Simulation, synthetic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ui import data as D  # noqa: E402

# Fixed categorical order (Okabe-Ito, colour-blind safe); a colour follows the
# series' position in the user's selection, never its rank in the data.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
MUTED = "rgba(90,90,90,0.35)"
VIEWS = ["Run browser", "Time–station diagram", "Delay and fairness distributions", "Fairness–efficiency plot",
         "Policy comparison", "Streaming health"]

st.set_page_config(page_title="FAIR-Rail results (simulation, synthetic)", layout="wide")


@st.cache_data
def _csv(path: str) -> pd.DataFrame:
    return D.read_csv(Path(path))


@st.cache_data
def _trace(path: str):
    return D.read_trace(Path(path))


def header(title: str, source: str | None = None) -> None:
    st.title(title)
    st.caption(f"**{D.LABEL}.** Konkan-derived scenarios with synthetic disruptions. Read-only view of stored "
               f"result files; no metric is recomputed here." + (f" Source: `{source}`." if source else ""))


def _rel(p: Path) -> str:
    return str(p.relative_to(D.ROOT)).replace("\\", "/")


def _layout(fig: go.Figure, height: int = 520) -> go.Figure:
    fig.update_layout(height=height, template="plotly_white", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def _missing(what: str) -> None:
    st.info(f"{what} is not in this checkout (local-only files under `results/runs/`, or a run not made yet). "
            "Nothing is rebuilt here.")


# ------------------------------------------------------------------ views
def run_browser() -> None:
    files = D.available(D.RUN_FILES)
    src = st.selectbox("Result set", list(files))
    header("Run browser", _rel(files[src]))
    df = _csv(str(files[src]))
    c1, c2 = st.columns(2)
    pols = c1.multiselect("Policy (all if empty)", sorted(df["policy"].astype(str).unique())) if "policy" in df else []
    scens = c2.multiselect("Scenario (all if empty)", sorted(df["scenario"].astype(str).unique())) if "scenario" in df else []
    view = df
    if pols:
        view = view[view["policy"].astype(str).isin(pols)]
    if scens:
        view = view[view["scenario"].astype(str).isin(scens)]
    m = st.columns(3)
    m[0].metric("Runs shown (n)", len(view))
    if "status" in view:
        m[1].metric("Runs not completed", int((view["status"] != "completed").sum()))
    if "n_unfinished" in view:
        m[2].metric("Unfinished trains (sum over runs shown)", int(view["n_unfinished"].sum()))
    st.dataframe(view, width="stretch", hide_index=True)


def time_station() -> None:
    folders = D.trace_files()
    if not folders:
        header("Time–station diagram")
        _missing("No stored trace")
        return
    folder = st.selectbox("Trace folder", list(folders))
    f = st.selectbox("Trace", folders[folder], format_func=lambda p: p.name)
    header("Time–station diagram", _rel(f))
    hdr, events, trains, end = _trace(str(f))
    unfinished = [t for t in trains if t.get("status") != "finished"]
    m = st.columns(4)
    m[0].metric("Trains (n)", len(trains))
    m[1].metric("Unfinished trains", len(unfinished))
    m[2].metric("Run status", end.get("status", "?"))
    m[3].metric("Policy", hdr.get("policy") or "?")
    st.caption(f"Instance `{hdr.get('instance')}`, simulator seed {hdr.get('seed')}, trace schema {hdr.get('schema')}.")
    pts = D.time_station_points(events)
    stations = D.station_order(events)
    y = {s: k for k, s in enumerate(stations)}
    ids = sorted(pts["train"].unique())
    hl = st.selectbox("Highlight a train", ["none"] + [str(i) for i in ids])
    fig = go.Figure()
    for i in ids:
        p = pts[pts["train"] == i]
        on = hl == str(i)
        fig.add_trace(go.Scatter(x=p["t_s"] / 3600, y=p["station"].map(y), mode="lines", name=str(i),
                                 line=dict(width=3 if on else 1, color=PALETTE[0] if on else MUTED),
                                 showlegend=False, customdata=p[["event", "station", "t_s"]],
                                 hovertemplate=f"train {i}<br>%{{customdata[0]}} %{{customdata[1]}}"
                                               "<br>t = %{customdata[2]} s<extra></extra>"))
    fig.update_yaxes(tickvals=list(y.values()), ticktext=list(y), title="station (line order)")
    fig.update_xaxes(title="simulated time (h)")
    st.plotly_chart(_layout(fig, 640), width="stretch")
    st.caption("Lines join each train's stored station events (enter, depart, arrive, exit). Time axis in hours "
               "of the simulated clock.")
    st.subheader("Train records (stored)")
    st.dataframe(pd.DataFrame(trains), width="stretch", hide_index=True)


def distributions() -> None:
    header("Delay and fairness distributions")
    st.subheader("Per-policy summaries with 95% bootstrap CIs (stored)")
    sums = D.available(D.SUMMARY_FILES)
    src = st.selectbox("Summary", list(sums))
    df = _csv(str(sums[src]))
    cols = [c for c in ("group", "runs", "horizon", "deadlocks", "completion") if c in df]
    metrics = [m for m in ("mean_d", "p95_d", "gini_d", "worst_decile_mean_d", "max_W_s", "starved_600",
                           "starved_1200", "starved_1800") if m in df]
    shown = df[cols + [c for m in metrics for c in (m, f"{m}_ci95_lo", f"{m}_ci95_hi")]]
    st.caption(f"Source: `{_rel(sums[src])}`. `d_i` = delay per section (s); starvation = a waiting spell "
               "longer than τ (600/1200/1800 s). n = `runs` (scenarios × seeds).")
    st.dataframe(shown, width="stretch", hide_index=True)

    st.subheader("Per-train distributions (stored per-train tables)")
    tabs = D.available(D.TRAIN_TABLES)
    if not tabs:
        _missing("The per-train tables")
        return
    tsrc = st.selectbox("Per-train table", list(tabs))
    tt = _csv(str(tabs[tsrc]))
    pols = sorted(tt["policy"].astype(str).unique())
    sel = st.multiselect("Policies (up to 8)", pols, default=pols[:2], max_selections=8)
    col = st.radio("Value", list(D.TRAIN_COLUMNS), format_func=D.TRAIN_COLUMNS.get, horizontal=True)
    fig = go.Figure()
    rows = []
    for k, p in enumerate(sel):
        v = tt.loc[tt["policy"].astype(str) == p, col]
        fig.add_trace(go.Histogram(x=v, name=p, opacity=0.55, marker_color=PALETTE[k], nbinsx=60))
        sub = tt[tt["policy"].astype(str) == p]
        rows.append({"policy": p, "trains (n)": len(sub), "runs": sub[["scenario"]].drop_duplicates().shape[0],
                     "unfinished trains": int((sub["status"] != "finished").sum())})
    if col == "max_spell_s":
        for tau in D.TAUS_S:
            fig.add_vline(x=tau, line_dash="dot", line_color="#555", annotation_text=f"τ = {tau // 60} min")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=D.TRAIN_COLUMNS[col])
    fig.update_yaxes(title="trains")
    st.plotly_chart(_layout(fig), width="stretch")
    st.caption(f"Source: `{_rel(tabs[tsrc])}`. Histogram of the stored per-train values; a train is starved at τ "
               "when its longest spell exceeds τ (stored `starved_*` columns).")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def pareto() -> None:
    sums = D.available(D.SUMMARY_FILES)
    src = st.selectbox("Summary", list(sums))
    header("Fairness–efficiency plot", _rel(sums[src]))
    df = _csv(str(sums[src]))
    ms = D.ci_columns(df)
    c1, c2 = st.columns(2)
    x = c1.selectbox("Efficiency (x)", ms, index=ms.index("total_delay_s") if "total_delay_s" in ms else 0)
    y = c2.selectbox("Fairness (y)", ms, index=ms.index("starved_1200") if "starved_1200" in ms else 0)
    groups = list(df["group"].astype(str))
    sel = st.multiselect("Groups (all if empty)", groups)
    view = df if not sel else df[df["group"].astype(str).isin(sel)]
    fig = go.Figure(go.Scatter(
        x=view[x], y=view[y], mode="markers", text=view["group"], marker=dict(size=10, color=PALETTE[0]),
        error_x=dict(type="data", symmetric=False, array=view[f"{x}_ci95_hi"] - view[x],
                     arrayminus=view[x] - view[f"{x}_ci95_lo"], thickness=1),
        error_y=dict(type="data", symmetric=False, array=view[f"{y}_ci95_hi"] - view[y],
                     arrayminus=view[y] - view[f"{y}_ci95_lo"], thickness=1),
        customdata=view[["runs"]], hovertemplate="%{text}<br>x = %{x}<br>y = %{y}<br>n = %{customdata[0]}<extra></extra>"))
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    st.plotly_chart(_layout(fig, 600), width="stretch")
    st.caption("Means over runs with stored 95% bootstrap CIs. Lower is better on both axes for delay and "
               "starvation. Points are the stored group means; no frontier is computed here.")
    keep = ["group", "runs"] + [c for m in (x, y) for c in (m, f"{m}_ci95_lo", f"{m}_ci95_hi")]
    keep += [c for c in ("horizon", "deadlocks", "completion") if c in view]
    st.dataframe(view[list(dict.fromkeys(keep))], width="stretch", hide_index=True)


def comparison() -> None:
    files = D.available(D.COMPARISON_FILES)
    src = st.selectbox("Comparison family", list(files))
    header("Policy comparison", _rel(files[src]))
    df = _csv(str(files[src]))
    metrics = sorted(df["metric"].astype(str).unique())
    msel = st.multiselect("Metric (all if empty)", metrics)
    view = df if not msel else df[df["metric"].astype(str).isin(msel)]
    lab = view["policy"].astype(str) + " vs " + view["reference"].astype(str) + " · " + view["metric"].astype(str)
    if "fault_type" in view:
        lab = view["fault_type"].astype(str) + " · " + lab
    fig = go.Figure(go.Scatter(
        x=view["ratio"], y=lab, mode="markers", marker=dict(size=9, color=PALETTE[0]),
        error_x=dict(type="data", symmetric=False, array=view["ratio_ci95_hi"] - view["ratio"],
                     arrayminus=view["ratio"] - view["ratio_ci95_lo"], thickness=1),
        customdata=view[["holm_p", "wilcoxon_n"]],
        hovertemplate="ratio %{x}<br>Holm p = %{customdata[0]}<br>n = %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=1, line_color="#555", line_dash="dot")
    fig.update_xaxes(title="ratio policy / reference (95% bootstrap CI)")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(_layout(fig, max(320, 26 * len(view) + 120)), width="stretch")
    st.caption("Paired over scenarios; Wilcoxon signed-rank with Holm correction within each family, as stored. "
               "n = `wilcoxon_n` (scenarios).")
    st.dataframe(view, width="stretch", hide_index=True)


def streaming() -> None:
    header("Streaming health (E6)", "results/p7/")
    f = D.STREAM_FILES
    if not f["runs"].exists():
        _missing("The E6 run file `results/p7/e6_runs.csv`")
        return
    if f["checks"].exists():
        ck = D.read_json(f["checks"])
        m = st.columns(4)
        m[0].metric("E6 checks", "pass" if ck.get("pass") else "FAIL")
        m[1].metric("Zero-fault streamed = in-process",
                    f"{ck['zero_fault_streamed_equals_inprocess']} / {ck['zero_fault_runs']}")
        m[2].metric("Faulted streamed = in-process", f"{ck['faulted_streamed_equals_inprocess']} / {ck['faulted_runs']}")
        m[3].metric("Closed-loop replay identical", f"{ck['closed_loop_replay_identical']} / {ck['runs']}")
        st.caption("Validation scenarios only; the test scenarios are not used in P7. Wall-clock times are "
                   "reported separately from simulated time.")
        st.json(ck, expanded=False)
    runs = _csv(str(f["runs"]))
    st.subheader("Wall clock: round trip per watermark (ms), per run")
    fig = go.Figure()
    for k, c in enumerate(("st_rt_ms_p50", "st_rt_ms_p95", "st_transport_ms_p95")):
        fig.add_trace(go.Box(y=runs[c], name=c, marker_color=PALETTE[k], boxpoints="all", jitter=0.4))
    fig.update_yaxes(title="milliseconds (wall clock)")
    st.plotly_chart(_layout(fig, 380), width="stretch")
    st.subheader("Simulated time: delivery delay per run, by fault level (s)")
    fig2 = go.Figure()
    for k, lv in enumerate(dict.fromkeys(runs["level"].astype(str))):
        fig2.add_trace(go.Box(y=runs.loc[runs["level"].astype(str) == lv, "st_sim_latency_s_mean"], name=lv,
                              marker_color=PALETTE[k % len(PALETTE)], boxpoints="all"))
    fig2.update_yaxes(title="mean delivery delay (simulated s)")
    st.plotly_chart(_layout(fig2, 380), width="stretch")
    st.caption("Simulated delay includes the wait until the dispatcher's next decision time, so it is above zero "
               "even without faults.")
    st.subheader(f"Streamed runs (n = {len(runs)})")
    st.dataframe(runs, width="stretch", hide_index=True)
    if f["load"].exists():
        st.subheader("Load test")
        st.dataframe(_csv(str(f["load"])), width="stretch", hide_index=True)


PAGES = dict(zip(VIEWS, (run_browser, time_station, distributions, pareto, comparison, streaming)))

with st.sidebar:
    st.markdown("### FAIR-Rail results")
    st.caption(f"**{D.LABEL}.** Read-only. No live-operation controls.")
    page = st.radio("View", VIEWS)

PAGES[page]()
