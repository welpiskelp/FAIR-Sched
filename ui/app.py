"""FAIR-Rail results UI (R12, P7): read-only views over stored result files.

    streamlit run ui/app.py

Every number shown is read from a stored file (``src/ui/data.py``); nothing is
recomputed. The corridor replay draws stored trace events; the live panel
only reads the broker's offsets. No live-operation controls: filters,
playback and a monitor switch only. Simulation, synthetic.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import theme as T  # noqa: E402
from src.ui import data as D  # noqa: E402
from src.ui import live as L  # noqa: E402

VIEWS = ["Corridor replay", "Stored runs", "Delay and waiting", "Fairness against delay", "Policy comparisons",
         "Streaming pipeline"]

st.set_page_config(page_title="FAIR-Rail results (simulation, synthetic)", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_data
def _csv(path: str) -> pd.DataFrame:
    return D.read_csv(Path(path))


@st.cache_data
def _trace(path: str):
    return D.read_trace(Path(path))


def _rel(p: Path) -> str:
    return str(p.relative_to(D.ROOT)).replace("\\", "/")


def page(title: str, lede: str) -> None:
    st.title(title)
    st.markdown(f'<p class="fr-lede">{lede}</p>', unsafe_allow_html=True)


def note(source: str | None = None) -> None:
    st.caption(f"**{D.LABEL}.** Konkan-derived scenarios with synthetic disruptions. Read-only view of stored "
               f"result files; no metric is recomputed here." + (f" Source: `{source}`." if source else ""))


def show(fig: go.Figure, height: int) -> None:
    fig.update_layout(template=T.TEMPLATE, height=height)
    st.plotly_chart(fig, width="stretch", theme=None)


def missing(what: str) -> None:
    st.info(f"{what} is not in this checkout: it lives under `results/runs/` (kept local) or comes from a run "
            "not made yet. Nothing is rebuilt here.")


def hms(t: int) -> str:
    return f"{t // 3600} h {t % 3600 // 60:02d} min"


# ------------------------------------------------------------------ corridor replay
@st.cache_data(show_spinner="Reading the trace")
def replay_figure(path: str, step_s: int, highlight: str) -> go.Figure:
    _, events, _, _ = D.read_trace(Path(path))
    stations = D.station_order(events)
    index = {s: k for k, s in enumerate(stations)}
    n = len(stations)
    paths = D.time_station_points(events)
    pos = D.replay_positions(events, step_s)
    holds = D.dispatcher_holds(events)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.24, 0.76], vertical_spacing=0.03)
    for lane in (-1, 1):                                   # the two running lanes of the strip
        fig.add_trace(go.Scatter(x=[-0.5, n - 0.5], y=[lane, lane], mode="lines", hoverinfo="skip",
                                 line=dict(color=T.STEEL, width=2), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=list(range(n)), y=[0] * n, mode="markers", text=stations, hoverinfo="text",
                             marker=dict(symbol="line-ns", size=34, line=dict(color=T.RULE, width=1)),
                             showlegend=False), row=1, col=1)
    for tr in sorted(paths["train"].unique()):            # stored station events, joined per train
        p = paths[paths["train"] == tr]
        on = highlight == str(tr)
        fig.add_trace(go.Scatter(
            x=p["station"].map(index), y=p["t_s"] / 3600, mode="lines", showlegend=False,
            line=dict(color=T.HIGHLIGHT if on else T.STEEL, width=2.6 if on else 1),
            opacity=1 if on else 0.6, customdata=p[["event", "station", "t_s"]],
            hovertemplate=f"Train {tr}<br>%{{customdata[0]}} at %{{customdata[1]}}<br>t = %{{customdata[2]}} s"
                          "<extra></extra>"), row=2, col=1)
    if len(holds):
        fig.add_trace(go.Scatter(x=holds["x"], y=holds["t_s"] / 3600, mode="markers", name=D.POLICY_HOLD,
                                 marker=dict(symbol="diamond", size=3.5, color=T.POLICY_HOLD, opacity=0.45),
                                 showlegend=False,
                                 customdata=holds[["train", "resource", "t_s"]],
                                 hovertemplate="Train %{customdata[0]} held by the dispatcher at "
                                               "%{customdata[1]}<br>t = %{customdata[2]} s<extra></extra>"),
                      row=2, col=1)

    styles = {D.RUNNING: ("circle", T.RUNNING, 0), D.POLICY_HOLD: ("diamond", T.POLICY_HOLD, 0),
              D.BLOCKED: ("square-open", T.BLOCKED, 2)}

    def frame_data(g: pd.DataFrame) -> list[go.Scatter]:
        g = g.copy()
        g["stack"] = g.groupby(["x", "lane"]).cumcount()
        g["y"] = g["lane"] * (1 + 0.3 * g["stack"])
        g["t_txt"] = g["event_t"].map(hms)
        out = []
        for state, (sym, col, lw) in styles.items():
            s = g[g["state"] == state]
            size = [15 if highlight == str(t) else 10 for t in s["train"]]
            out.append(go.Scatter(
                x=s["x"], y=s["y"], ids=s["train"].astype(str), mode="markers", name=state,
                marker=dict(symbol=sym, size=size, color=col, line=dict(color=col, width=lw)),
                customdata=s[["train", "state", "resource", "event", "t_txt", "reason"]],
                hovertemplate="Train %{customdata[0]}<br>%{customdata[1]} at %{customdata[2]}<br>"
                              "latest event: %{customdata[3]} at %{customdata[4]}<br>%{customdata[5]}<extra></extra>"))
        return out

    times = sorted(pos["frame_t"].unique())
    groups = dict(tuple(pos.groupby("frame_t")))
    first = times[0]
    dyn0 = len(fig.data)
    for tr in frame_data(groups[first]):
        fig.add_trace(tr, row=1, col=1)
    fig.add_trace(go.Scatter(x=[-0.5, n - 0.5], y=[first / 3600] * 2, mode="lines", hoverinfo="skip",
                             line=dict(color=T.TEXT, width=1, dash="dot"), showlegend=False), row=2, col=1)
    dyn = list(range(dyn0, dyn0 + 4))
    fig.frames = [go.Frame(name=str(ft), traces=dyn,
                           data=frame_data(groups[ft]) + [go.Scatter(x=[-0.5, n - 0.5], y=[ft / 3600] * 2)])
                  for ft in times]

    ticks = list(range(0, n, 4))
    fig.update_xaxes(range=[-0.8, n - 0.2], showgrid=False, row=1, col=1)
    fig.update_xaxes(tickvals=ticks, ticktext=[stations[k] for k in ticks], row=2, col=1)
    fig.update_yaxes(range=[-2.6, 2.6], showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(autorange="reversed", title="simulated time (h)", ticksuffix=" h", row=2, col=1)
    fig.add_annotation(x=-0.6, y=1.75, xref="x", yref="y", xanchor="left", showarrow=False,
                       text=f"towards {stations[-1]}", font=dict(color=T.MUTED, size=12))
    fig.add_annotation(x=-0.6, y=-1.75, xref="x", yref="y", xanchor="left", showarrow=False,
                       text=f"towards {stations[0]}", font=dict(color=T.MUTED, size=12))
    anim = dict(frame=dict(duration=110, redraw=False), transition=dict(duration=90, easing="linear"),
                fromcurrent=True, mode="immediate")
    fig.update_layout(
        showlegend=False, hovermode="closest", margin=dict(l=70, r=16, t=10, b=96),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.055, xanchor="left", yanchor="top",
                          showactive=False,
                          bgcolor=T.SURFACE, bordercolor=T.STEEL, font=dict(color=T.TEXT), pad=dict(r=8, t=4),
                          buttons=[dict(label="Play", method="animate", args=[None, anim]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.13, len=0.87, y=-0.045, yanchor="top", pad=dict(t=0, b=0),
                      bgcolor=T.RULE, activebgcolor=T.RUNNING, bordercolor=T.RULE, ticklen=0, minorticklen=0,
                      font=dict(color="rgba(0,0,0,0)", size=1),
                      currentvalue=dict(prefix="Simulated time ", font=dict(color=T.TEXT, size=14)),
                      steps=[dict(label=hms(int(ft)), method="animate",
                                  args=[[str(ft)], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                        transition=dict(duration=0))]) for ft in times])])
    return fig


def corridor_replay() -> None:
    st.title("Konkan corridor replay")
    st.markdown("<p class='fr-lede'>Press play or drag the timeline to watch a stored run. Each train sits where "
                "its latest recorded event puts it. The strip on top is the line at that moment; the graph below "
                "is every train's path, time running down.</p>", unsafe_allow_html=True)
    folders = D.trace_files()
    if not folders:
        st.caption(f"**{D.LABEL}.**")
        missing("A stored trace")
        return
    c1, c2, c3, c4 = st.columns([1.1, 1.5, 0.8, 0.8])
    folder = c1.selectbox("Run folder", list(folders))
    f = c2.selectbox("Trace", folders[folder], format_func=lambda p: p.name.removesuffix(".jsonl.gz"))
    hdr, events, trains, end = _trace(str(f))
    ids = sorted({t["train"] for t in trains})
    step_min = c3.select_slider("Frame every", options=[2, 5, 10, 20], value=5, format_func=lambda m: f"{m} min")
    hl = c4.selectbox("Follow a train", ["none"] + [str(i) for i in ids])
    st.caption(f"**{D.LABEL}.** Konkan-derived scenarios with synthetic disruptions. Read-only view of a stored "
               f"trace; no metric is recomputed here. Source: `{_rel(f)}`.")
    unfinished = [t for t in trains if t.get("status") != "finished"]
    n_pol = sum(1 for e in events if e.get("ev") == "hold" and e.get("feasible"))
    m = st.columns(4)
    m[0].metric("Trains", len(trains))
    m[1].metric("Unfinished trains", len(unfinished))
    m[2].metric("Holds of a train that could move", n_pol)
    m[3].metric("Run status", end.get("status", "?"))
    st.markdown(f'<div class="fr-key"><span><i class="run"></i>{D.RUNNING}</span>'
                f'<span><i class="pol"></i>{D.POLICY_HOLD} (it could have moved)</span>'
                f'<span><i class="blk"></i>{D.BLOCKED}</span></div>', unsafe_allow_html=True)
    show(replay_figure(str(f), step_min * 60, hl), 820)
    st.caption(f"Policy `{hdr.get('policy') or '?'}`, instance `{hdr.get('instance')}`, simulator seed "
               f"{hdr.get('seed')}. Trains at the same station stack outwards from their lane. Amber diamonds in "
               "the graph are the stored holds the trace marks feasible.")
    with st.expander("Train records (stored)"):
        st.dataframe(pd.DataFrame(trains), width="stretch", hide_index=True)


# ------------------------------------------------------------------ stored runs
def stored_runs() -> None:
    page("Stored runs", "Every run of a result set as it was recorded: status, unfinished trains, checker "
         "outcome and timing. Filter by policy or scenario.")
    files = D.available(D.RUN_FILES)
    src = st.selectbox("Result set", list(files))
    note(_rel(files[src]))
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
    m[0].metric("Runs shown", len(view))
    if "status" in view:
        m[1].metric("Runs not completed", int((view["status"] != "completed").sum()))
    if "n_unfinished" in view:
        m[2].metric("Unfinished trains in these runs", int(view["n_unfinished"].sum()))
    st.dataframe(view, width="stretch", hide_index=True)


# ------------------------------------------------------------------ distributions
def delay_and_waiting() -> None:
    page("How delay and waiting are spread", "Per-policy means with their 95% bootstrap CIs, then the per-train "
         "values behind them. A train is starved at τ when its longest waiting spell exceeds τ.")
    sums = D.available(D.SUMMARY_FILES)
    src = st.selectbox("Summary", list(sums))
    note(_rel(sums[src]))
    df = _csv(str(sums[src]))
    cols = [c for c in ("group", "runs", "horizon", "deadlocks", "completion") if c in df]
    metrics = [m for m in ("mean_d", "p95_d", "gini_d", "worst_decile_mean_d", "max_W_s", "starved_600",
                           "starved_1200", "starved_1800") if m in df]
    st.dataframe(df[cols + [c for m in metrics for c in (m, f"{m}_ci95_lo", f"{m}_ci95_hi")]], width="stretch",
                 hide_index=True)
    st.caption("`d_i` is delay per section in seconds; n = `runs` (scenarios times seeds).")

    st.header("Per-train values")
    tabs = D.available(D.TRAIN_TABLES)
    if not tabs:
        missing("The per-train tables")
        return
    c1, c2 = st.columns([1, 1])
    tsrc = c1.selectbox("Per-train table", list(tabs))
    col = c2.radio("Value", list(D.TRAIN_COLUMNS), format_func=D.TRAIN_COLUMNS.get, horizontal=True)
    tt = _csv(str(tabs[tsrc]))
    pols = sorted(tt["policy"].astype(str).unique())
    sel = st.multiselect("Policies (up to six)", pols, default=pols[:2], max_selections=6)
    fig = go.Figure()
    rows = []
    for k, p in enumerate(sel):
        sub = tt[tt["policy"].astype(str) == p]
        fig.add_trace(go.Histogram(x=sub[col], name=p, marker_color=T.SERIES[k], nbinsx=50,
                                   marker_line=dict(color=T.PANEL, width=1)))
        rows.append({"policy": p, "trains": len(sub), "runs": sub["scenario"].nunique(),
                     "unfinished trains": int((sub["status"] != "finished").sum())})
    if col == "max_spell_s":
        for tau in D.TAUS_S:
            fig.add_vline(x=tau, line_dash="dot", line_color=T.MUTED, annotation_text=f"τ = {tau // 60} min",
                          annotation_font_color=T.MUTED)
    fig.update_layout(barmode="group", bargap=0.12, legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(title=D.TRAIN_COLUMNS[col])
    fig.update_yaxes(title="trains")
    show(fig, 460)
    st.caption(f"Source: `{_rel(tabs[tsrc])}`. Histogram of stored per-train values.")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ------------------------------------------------------------------ fairness against delay
def fairness_against_delay() -> None:
    page("Fairness against delay", "Each point is a policy group's stored mean, with its 95% bootstrap CI on both "
         "axes. Lower is better on both for delay and starvation.")
    sums = D.available(D.SUMMARY_FILES)
    src = st.selectbox("Summary", list(sums))
    note(_rel(sums[src]))
    df = _csv(str(sums[src]))
    ms = D.ci_columns(df)
    c1, c2 = st.columns(2)
    x = c1.selectbox("Delay measure (x)", ms, index=ms.index("total_delay_s") if "total_delay_s" in ms else 0)
    y = c2.selectbox("Fairness measure (y)", ms, index=ms.index("starved_1200") if "starved_1200" in ms else 0)
    sel = st.multiselect("Groups (all if empty)", list(df["group"].astype(str)))
    view = df if not sel else df[df["group"].astype(str).isin(sel)]
    # direct labels for points with room around them; crowded points keep hover and the table
    xs, ys = view[x].to_numpy(dtype=float), view[y].to_numpy(dtype=float)
    dx, dy = max(1e-12, xs.max() - xs.min()), max(1e-12, ys.max() - ys.min())
    roomy = [all(abs(xs[i] - xs[j]) > 0.06 * dx or abs(ys[i] - ys[j]) > 0.05 * dy
                 for j in range(len(xs)) if j != i) for i in range(len(xs))]
    labels = [g if r else "" for g, r in zip(view["group"].astype(str), roomy)]
    fig = go.Figure(go.Scatter(
        x=view[x], y=view[y], mode="markers+text", text=labels, textposition="middle right",
        textfont=dict(color=T.MUTED, size=12), hovertext=view["group"],
        marker=dict(size=11, color=T.RUNNING, line=dict(color=T.PANEL, width=2)),
        error_x=dict(type="data", symmetric=False, array=view[f"{x}_ci95_hi"] - view[x],
                     arrayminus=view[x] - view[f"{x}_ci95_lo"], thickness=1, color=T.STEEL),
        error_y=dict(type="data", symmetric=False, array=view[f"{y}_ci95_hi"] - view[y],
                     arrayminus=view[y] - view[f"{y}_ci95_lo"], thickness=1, color=T.STEEL),
        customdata=view[["runs"]],
        hovertemplate="%{hovertext}<br>x = %{x}<br>y = %{y}<br>n = %{customdata[0]}<extra></extra>"))
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    show(fig, 560)
    st.caption("Stored group means; no frontier is computed here. n = `runs`. Points too close together to "
               "label: hover them, or pick groups above.")
    keep = ["group", "runs"] + [c for m in (x, y) for c in (m, f"{m}_ci95_lo", f"{m}_ci95_hi")]
    keep += [c for c in ("horizon", "deadlocks", "completion") if c in view]
    st.dataframe(view[list(dict.fromkeys(keep))], width="stretch", hide_index=True)


# ------------------------------------------------------------------ comparisons
def policy_comparisons() -> None:
    page("Policy comparisons", "Each row compares a policy with its reference, paired over scenarios. The ratio "
         "is policy over reference; left of the dotted line means lower.")
    files = D.available(D.COMPARISON_FILES)
    src = st.selectbox("Comparison family", list(files))
    note(_rel(files[src]))
    df = _csv(str(files[src]))
    msel = st.multiselect("Metric (all if empty)", sorted(df["metric"].astype(str).unique()))
    view = df if not msel else df[df["metric"].astype(str).isin(msel)]
    lab = view["policy"].astype(str) + " vs " + view["reference"].astype(str) + ", " + view["metric"].astype(str)
    if "fault_type" in view:
        lab = view["fault_type"].astype(str) + ": " + lab
    sig = view["holm_p"] < 0.05
    fig = go.Figure(go.Scatter(
        x=view["ratio"], y=lab, mode="markers",
        marker=dict(size=10, color=[T.RUNNING if s else T.PANEL for s in sig], line=dict(color=T.RUNNING, width=1.5)),
        error_x=dict(type="data", symmetric=False, array=view["ratio_ci95_hi"] - view["ratio"],
                     arrayminus=view["ratio"] - view["ratio_ci95_lo"], thickness=1, color=T.STEEL),
        customdata=view[["holm_p", "wilcoxon_n"]],
        hovertemplate="ratio %{x}<br>Holm p = %{customdata[0]}<br>n = %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=1, line_color=T.MUTED, line_dash="dot")
    fig.update_xaxes(title="ratio, policy over reference (95% bootstrap CI)")
    fig.update_yaxes(autorange="reversed")
    show(fig, max(320, 26 * len(view) + 120))
    st.caption("Filled points: Holm-corrected p < 0.05 within the family, as stored. n = `wilcoxon_n` (scenarios).")
    st.dataframe(view, width="stretch", hide_index=True)


# ------------------------------------------------------------------ streaming
def _live_panel() -> None:
    if not L.broker_up():
        st.markdown('<p><span class="fr-pulse off"></span>The Kafka broker is not running. Start it with '
                    '<code>docker compose -f docker/kafka-compose.yml up -d</code>; this panel picks it up within '
                    'two seconds.</p>', unsafe_allow_html=True)
        return
    try:
        snap = L.snapshot()
    except Exception as e:  # noqa: BLE001 - a monitor must not take the page down
        st.warning(f"The broker answered but could not be read: {e}")
        return
    hist = st.session_state.setdefault("live_hist", deque(maxlen=90))
    hist.append(snap)
    topics = list(snap["offsets"])
    rates = {t: 0.0 for t in topics}
    if len(hist) > 1:
        a, b = hist[-2], hist[-1]
        dt = max(1e-6, b["t"] - a["t"])
        rates = {t: max(0.0, ((b["offsets"][t] or 0) - (a["offsets"][t] or 0)) / dt) for t in topics}
    busy = any(r > 0 for r in rates.values())
    st.markdown(f'<p><span class="fr-pulse{"" if busy else " off"}"></span>'
                f'{"Records are flowing." if busy else "Broker up, no traffic right now."} '
                'Updated every two seconds.</p>', unsafe_allow_html=True)
    m = st.columns(3)
    m[0].metric("Line topic, Kafka messages per second", f"{rates.get(topics[0], 0):.0f}")
    m[1].metric("Observed topic, Kafka messages per second", f"{rates.get(topics[1], 0):.0f}")
    m[2].metric("Messages stored on the line topic", f"{snap['offsets'].get(topics[0]) or 0:,}")
    if len(hist) > 2:
        xs = [h["t"] - hist[-1]["t"] for h in list(hist)[1:]]
        fig = go.Figure()
        for k, t in enumerate(topics):
            ys = [max(0.0, ((b["offsets"][t] or 0) - (a["offsets"][t] or 0)) / max(1e-6, b["t"] - a["t"]))
                  for a, b in zip(list(hist)[:-1], list(hist)[1:])]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=t, line=dict(color=T.SERIES[k], width=2)))
        fig.update_xaxes(title="seconds ago")
        fig.update_yaxes(title="Kafka messages per second", rangemode="tozero")
        fig.update_layout(legend=dict(orientation="h", y=1.15, x=0))
        show(fig, 260)
    lt = snap["latest"]
    if lt:
        sim_t = f", simulated time {hms(lt['t'])}" if isinstance(lt.get("t"), int) else ""
        st.caption(f"Newest line record: `{lt['type']}` of run `{lt['run']}`{sim_t}. Each Kafka message carries one "
                   "batch of records.")


def streaming_pipeline() -> None:
    page("Streaming pipeline", "The P6 observation channel carried over Kafka: the line publishes events, a fault "
         "stage applies the faults, the dispatcher's estimator reads the result. Below, the E6 checks and a live "
         "view of the broker.")
    note("results/p7/")
    f = D.STREAM_FILES
    if f["checks"].exists():
        ck = D.read_json(f["checks"])
        m = st.columns(4)
        m[0].metric("E6 checks", "pass" if ck.get("pass") else "FAIL")
        m[1].metric("Zero-fault runs equal to in-process",
                    f"{ck['zero_fault_streamed_equals_inprocess']} of {ck['zero_fault_runs']}")
        m[2].metric("Faulted runs equal to in-process",
                    f"{ck['faulted_streamed_equals_inprocess']} of {ck['faulted_runs']}")
        m[3].metric("Replays identical", f"{ck['closed_loop_replay_identical']} of {ck['runs']}")
        st.caption("Validation scenarios only; the test scenarios are not used in P7. Wall-clock time is reported "
                   "apart from simulated time.")

    st.header("Broker, live")
    live = st.toggle("Watch the broker", value=True, help="Reads offsets only; never writes to the broker.")
    if live:
        st.fragment(run_every=2.0)(_live_panel)()
    else:
        st.caption("Monitor paused.")

    if not f["runs"].exists():
        missing("The E6 run file `results/p7/e6_runs.csv`")
        return
    runs = _csv(str(f["runs"]))
    st.header("Wall clock per streamed run")
    fig = go.Figure()
    for k, (c, name) in enumerate((("st_rt_ms_p50", "round trip, median"), ("st_rt_ms_p95", "round trip, 95th pct"),
                                   ("st_transport_ms_p95", "transport, 95th pct"))):
        fig.add_trace(go.Box(y=runs[c], name=name, marker_color=T.SERIES[k], boxpoints="all", jitter=0.45,
                             pointpos=0, line=dict(width=1)))
    fig.update_yaxes(title="milliseconds, wall clock")
    fig.update_layout(showlegend=False)
    show(fig, 360)
    st.header("Simulated delivery delay by fault level")
    fig2 = go.Figure()
    for k, lv in enumerate(dict.fromkeys(runs["level"].astype(str))):
        fig2.add_trace(go.Box(y=runs.loc[runs["level"].astype(str) == lv, "st_sim_latency_s_mean"], name=lv,
                              marker_color=T.SERIES[k % len(T.SERIES)], boxpoints="all", pointpos=0,
                              line=dict(width=1)))
    fig2.update_yaxes(title="mean delivery delay per run, simulated s")
    fig2.update_layout(showlegend=False)
    show(fig2, 360)
    st.caption("Simulated delay includes the wait until the dispatcher's next decision time, so it is above zero "
               "even without faults.")
    st.header(f"Streamed runs ({len(runs)})")
    st.dataframe(runs, width="stretch", hide_index=True)
    if f["load"].exists():
        st.header("Load test")
        st.dataframe(_csv(str(f["load"])), width="stretch", hide_index=True)


PAGES = dict(zip(VIEWS, (corridor_replay, stored_runs, delay_and_waiting, fairness_against_delay,
                         policy_comparisons, streaming_pipeline)))

with st.sidebar:
    st.markdown("## FAIR-Rail")
    st.caption(f"**{D.LABEL}.** Results of a dispatching-fairness study on the Konkan corridor. Read-only; no "
               "live-operation controls.")
    choice = st.radio("View", VIEWS)

PAGES[choice]()
