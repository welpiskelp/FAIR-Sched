"""FAIR-Rail results UI (R12, P7): read-only views over stored result files.

    streamlit run ui/app.py

Six pages, each answering one question in plain language:
Overview, Watch a run, Fairness vs delay, Unreliable data, Live streaming,
Raw data. Every number shown is read from a stored file (``src/ui/data.py``);
nothing is recomputed. Labels are translated into plain words, values are not.
The only arithmetic is for display: seconds shown as hours, and a stored
ratio shown as a percentage change (ratio − 1). No live-operation controls:
filters, playback and a monitor switch only. Simulation, synthetic.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import theme as T  # noqa: E402
from src.ui import data as D  # noqa: E402
from src.ui import live as L  # noqa: E402

VIEWS = ["Overview", "Watch a run", "Fairness vs delay", "Unreliable data", "Live streaming", "Raw data"]
TAU_COL = {10: "starved_600", 20: "starved_1200", 30: "starved_1800"}
KIND_COLOR = {"existing dispatcher": T.SERIES[0], "fairness method": T.SERIES[2]}
SHORT_LEVEL = {"lat30": "30 s", "lat120": "120 s", "loss5": "5%", "loss10": "10%", "reord10": "10%",
               "reord20": "20%", "dup10": "10%"}
P6_COLOR = {"fcfs": T.SERIES[0], "r7": T.SERIES[1], "rl": T.SERIES[2], "age": T.SERIES[3]}

st.set_page_config(page_title="FAIR-Rail results (simulation, synthetic)", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_data
def _csv(path: str) -> pd.DataFrame:
    return D.read_csv(Path(path))


@st.cache_data(show_spinner="Reading the per-train tables")
def _train_rows(key: str) -> pd.DataFrame:
    return D.train_rows_by_group(key)


@st.cache_data
def _trace(path: str):
    return D.read_trace(Path(path))


def _rel(p: Path) -> str:
    return str(p.relative_to(D.ROOT)).replace("\\", "/")


def page(title: str, lede: str) -> None:
    st.title(title)
    st.markdown(f'<p class="fr-lede">{lede}</p>', unsafe_allow_html=True)


def note(source: str | None = None) -> None:
    st.caption(f"**{D.LABEL}.** Konkan-derived scenarios with synthetic disruptions. Values are read from stored "
               "result files; nothing is recomputed here." + (f" Source: `{source}`." if source else ""))


def show(fig: go.Figure, height: int) -> None:
    fig.update_layout(template=T.TEMPLATE, height=height)
    st.plotly_chart(fig, width="stretch", theme=None)


def missing(what: str) -> None:
    st.info(f"{what} is not in this checkout. Pull the full repository, or re-run the phase that makes it "
            "(see instructions.md). Nothing is rebuilt here.")


def hms(t: int) -> str:
    return f"{t // 3600} h {t % 3600 // 60:02d} min"


def kind(group: str) -> str:
    return "fairness method" if group in D.FAIRNESS_METHODS else "existing dispatcher"


def pct(ratio: float) -> str:
    return f"{(ratio - 1) * 100:+.1f}%"


def explain(title: str, body: str) -> None:
    with st.expander(title):
        st.markdown(body)


GLOSSARY = """
- **Dispatcher (policy):** the rule that decides, whenever several trains want the same piece of single track,
  which one goes first. Every policy here is safe: a separate guard refuses any unsafe move.
- **FCFS (first come, first served):** the train that has been ready longest goes first. The simplest rule, and the
  reference everything is compared with.
- **Most delayed first:** the train that is furthest behind goes first.
- **Urgency rule:** FCFS plus an urgency score that grows while a train keeps being passed over (this study's
  fairness heuristic, "R7").
- **Fairness RL / delay-only RL:** dispatchers learned by reinforcement learning (PPO). The delay-only one is
  rewarded for low total delay; the fairness one is also penalised for long waits.
- **Starved:** a train is starved if, at least once, it waited longer than τ (10, 20 or 30 min) in one go. The
  "share starved" is the fraction of the 81 trains that were starved in a scenario.
- **Total delay:** the extra time all trains needed compared with running alone on an empty line, summed over the
  81 trains of one scenario. An unfinished train adds a 2 h penalty.
- **Scenario:** one simulated day-and-a-half of the Konkan timetable with random disruptions (late starts, a closed
  section, a station with a track out of use). Results are averaged over the 40 held-out **test** scenarios.
- **95% interval (the whiskers):** the range the average would likely fall in if the scenarios were drawn again
  (scenario bootstrap). Overlapping whiskers mean "no clear difference".
- **Significant:** the difference survives a paired statistical test after correcting for the number of tests
  (Wilcoxon signed-rank with Holm correction, p < 0.05).
"""


# ------------------------------------------------------------------ 1 overview
def _dot_chart(df: pd.DataFrame, col: str, scale: float, title: str, ref_group: str) -> go.Figure:
    df = df.iloc[::-1]
    fig = go.Figure()
    for k_name, color in KIND_COLOR.items():
        s = df[df["group"].map(kind) == k_name]
        fig.add_trace(go.Scatter(
            x=s[col] / scale, y=s["group"].map(D.friendly), mode="markers", name=k_name,
            marker=dict(size=12, color=color, line=dict(color=T.PANEL, width=2)),
            error_x=dict(type="data", symmetric=False, array=(s[f"{col}_ci95_hi"] - s[col]) / scale,
                         arrayminus=(s[col] - s[f"{col}_ci95_lo"]) / scale, thickness=1.5, color=color),
            hovertemplate="%{y}<br>%{x:.3~f}<extra></extra>"))
    ref = df[df["group"] == ref_group]
    if len(ref):
        fig.add_vline(x=float(ref[col].iloc[0]) / scale, line_dash="dot", line_color=T.MUTED,
                      annotation_text="FCFS", annotation_font_color=T.MUTED, annotation_position="top")
    fig.update_xaxes(title=title, rangemode="tozero")
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0), margin=dict(l=10, r=20, t=30, b=10))
    return fig


def overview() -> None:
    page("Do train dispatchers leave some trains waiting too long?",
         "On a single-track railway, trains running in opposite directions can only pass each other at stations. "
         "Whenever two trains want the same stretch of track, a dispatcher decides who goes first. This study "
         "simulated the Konkan corridor (59 stations, 81 trains of equal priority) to ask whether common "
         "dispatching rules make some trains wait far longer than others, and whether a fairer rule helps.")
    note("results/p4/g0_decision.json, results/p5/, results/p5b/, results/p6/g2_decision.json")
    dec = {k: D.read_json(p) for k, p in D.DECISION_FILES.items() if p.exists()}

    cards = [
        ("1. Is there unfairness?", "G0: " + ("PASS" if dec.get("g0", {}).get("g0_pass") else "see report"),
         "Yes, by the pre-registered test: long waits are concentrated on a minority of trains under every "
         "dispatcher. But most of that waiting (about 94%) is the single track itself, not the dispatcher's "
         "choices, and the standard rules all behave alike."),
        ("2. Does a fairness rule reduce it?",
         f"G1: {dec.get('g1', {}).get('verdict_rq2', '?')} · follow-up: {dec.get('g1b', {}).get('verdict_rq2_p5b', '?')}",
         "Not really. The urgency rule only beats the weak delay-only RL; against plain FCFS it changes nothing. "
         "The fairness RL starves more trains than FCFS."),
        ("3. Does unreliable data make it worse?", f"G2: {dec.get('g2', {}).get('verdict_rq3', '?')}",
         "A little. Late, lost or out-of-order messages raise the share of starved trains by 3–8%, but raise total "
         "delay much more (up to +52%). Bad data slows everyone rather than singling trains out."),
    ]
    cols = st.columns(3)
    for c, (q, verdict, text) in zip(cols, cards):
        with c.container(border=True):
            st.markdown(f"**{q}**")
            st.markdown(f'<p class="fr-verdict">{verdict}</p>', unsafe_allow_html=True)
            st.markdown(text)

    st.header("The main result in two charts")
    st.markdown("Each dot is the average over the 40 test scenarios; the whiskers are the 95% interval. "
                "**Left: lower means fewer trains left waiting. Right: lower means less delay overall.** "
                "Blue dots are the fairness methods this study built; teal dots are existing dispatchers.")
    p5, p5b = D.SUMMARY_FILES["P5 fairness policies, test"], D.SUMMARY_FILES["P5b fairness RL v2, test"]
    if not (p5.exists() and p5b.exists()):
        missing("The P5 and P5b summaries")
        return
    a, b = _csv(str(p5)), _csv(str(p5b))
    head = pd.concat([a[a["group"].isin(["fcfs_entry_time", "mdf", "khadilkar_rl", "ppo", "heur_t20", "rl_t20"])],
                      b[b["group"] == "v2_fair"]], ignore_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Share of trains starved (waited > 20 min)")
        show(_dot_chart(head, "starved_1200", 1, "share of the 81 trains", "fcfs_entry_time"), 430)
    with c2:
        st.subheader("Total delay per scenario (hours)")
        show(_dot_chart(head, "total_delay_s", 3600, "hours, all 81 trains together", "fcfs_entry_time"), 430)
    st.markdown("**How to read it.** FCFS (the dotted line) is hard to beat. About half of all trains wait more "
                "than 20 minutes at some point under every rule, because trains must take turns on single track. "
                "The urgency rule sits right on FCFS; the RL methods either starve more trains or cost far more "
                "delay. The one fix that made RL competitive (v2) did so by copying FCFS.")
    explain("What do these words mean?", GLOSSARY)


# ------------------------------------------------------------------ 2 watch a run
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


def watch_a_run() -> None:
    page("Watch a run", "Press Play (under the chart) or drag the timeline to replay one stored simulation. "
         "The strip on top is the line at that moment: trains going towards the high-numbered stations run on "
         "the upper lane, the others on the lower lane. The chart below draws every train's journey, with time "
         "running downwards; a vertical stretch is a train standing still.")
    folders = D.trace_files()
    if not folders:
        note()
        missing("A stored trace")
        return
    c1, c2, c3 = st.columns([1.2, 1.6, 0.8])
    folder = c1.selectbox("Set of runs", list(folders), format_func=lambda s: s.removeprefix("results/"))
    f = c2.selectbox("Run", folders[folder], format_func=lambda p: p.name.removesuffix(".jsonl.gz"))
    hdr, events, trains, end = _trace(str(f))
    ids = sorted({t["train"] for t in trains})
    hl = c3.selectbox("Follow a train", ["none"] + [str(i) for i in ids])
    note(_rel(f))
    unfinished = [t for t in trains if t.get("status") != "finished"]
    n_pol = sum(1 for e in events if e.get("ev") == "hold" and e.get("feasible"))
    m = st.columns(4)
    m[0].metric("Trains", len(trains))
    m[1].metric("Trains that did not finish", len(unfinished))
    m[2].metric("Times a train that could move was held", f"{n_pol:,}")
    m[3].metric("How the run ended", end.get("status", "?"))
    st.markdown(f'<div class="fr-key"><span><i class="run"></i>{D.RUNNING}</span>'
                f'<span><i class="pol"></i>{D.POLICY_HOLD}: it could have moved, the dispatcher chose another '
                f'train</span><span><i class="blk"></i>{D.BLOCKED}: the track ahead was not free</span></div>',
                unsafe_allow_html=True)
    show(replay_figure(str(f), 300, hl), 820)
    st.caption(f"Dispatcher `{hdr.get('policy') or '?'}`, scenario `{hdr.get('instance')}`, seed {hdr.get('seed')}. "
               "One frame every 5 simulated minutes; each train is drawn where its latest recorded event puts it "
               "(nothing is interpolated). Amber diamonds in the lower chart mark every moment the dispatcher held "
               "a train that could have moved.")
    with st.expander("The trains of this run (stored records)"):
        st.dataframe(pd.DataFrame(trains), width="stretch", hide_index=True)


# ------------------------------------------------------------------ 3 fairness vs delay
def fairness_vs_delay() -> None:
    page("Fairness vs delay",
         "Can a dispatcher leave fewer trains waiting a long time without making everyone later? Each dot is one "
         "dispatcher, averaged over the 40 test scenarios. <b>Down is fairer, left is faster.</b> The best place is "
         "the bottom-left corner.")
    sums = D.available({k: v for k, v in D.SUMMARY_FILES.items() if not k.startswith("P6")})
    if not sums:
        missing("The P5 summaries")
        return
    c1, c2, c3 = st.columns([1.3, 1, 1])
    src = c1.selectbox("Experiment", list(sums), format_func=lambda s: {
        "P5 fairness policies, test": "Stage 1: fairness rule and fairness RL",
        "P5b fairness RL v2, test": "Stage 1 follow-up: RL v2"}.get(s, s))
    tau = c2.radio("Starved means one wait longer than", [10, 20, 30], index=1, horizontal=True,
                   format_func=lambda m: f"{m} min")
    extra = c3.toggle("Show side variants", value=False,
                      help="Ablations, diagnostics and the two other FCFS tie-break rules.")
    note(_rel(sums[src]))
    df = _csv(str(sums[src]))
    view = df if extra else df[~df["group"].isin(D.SIDE_VARIANTS)]
    y = TAU_COL[tau]
    # direct labels only where a point has room; crowded points keep hover and the table
    lx, ly = np.log10(view["total_delay_s"].to_numpy(float)), view[y].to_numpy(float)
    dx, dy = max(1e-9, lx.max() - lx.min()), max(1e-9, ly.max() - ly.min())
    roomy = {g: all(abs(lx[i] - lx[j]) > 0.12 * dx or abs(ly[i] - ly[j]) > 0.06 * dy
                    for j in range(len(lx)) if j != i) for i, g in enumerate(view["group"])}
    fig = go.Figure()
    for k_name, color in KIND_COLOR.items():
        s = view[view["group"].map(kind) == k_name]
        fig.add_trace(go.Scatter(
            x=s["total_delay_s"] / 3600, y=s[y], mode="markers+text", name=k_name,
            text=[D.friendly(g) if roomy[g] else "" for g in s["group"]], hovertext=s["group"].map(D.friendly),
            textposition="middle right", textfont=dict(color=T.MUTED, size=11),
            marker=dict(size=12, color=color, line=dict(color=T.PANEL, width=2)),
            error_x=dict(type="data", symmetric=False, array=(s["total_delay_s_ci95_hi"] - s["total_delay_s"]) / 3600,
                         arrayminus=(s["total_delay_s"] - s["total_delay_s_ci95_lo"]) / 3600, thickness=1, color=color),
            error_y=dict(type="data", symmetric=False, array=s[f"{y}_ci95_hi"] - s[y],
                         arrayminus=s[y] - s[f"{y}_ci95_lo"], thickness=1, color=color),
            hovertemplate="%{hovertext}<br>total delay %{x:.1f} h<br>starved %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="total delay per scenario (hours, log scale) → slower", type="log")
    fig.update_yaxes(title=f"share of trains starved (> {tau} min) → less fair")
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0))
    show(fig, 560)
    st.caption("Dots too close together to label are dispatchers that perform almost identically (FCFS, the urgency "
               "rule and Khadilkar RL sit on top of each other): hover them, or read the table below.")

    st.header("Compared with FCFS, in plain words")
    cmp_file = {"P5 fairness policies, test": D.COMPARISON_FILES["P5 (G1) comparisons"],
                "P5b fairness RL v2, test": D.COMPARISON_FILES["P5b (G1 addendum) comparisons"]}[src]
    if cmp_file.exists():
        cmp = _csv(str(cmp_file))
        cmp = cmp[(cmp["reference"] == "fcfs_entry_time") & cmp["metric"].isin([y, "total_delay_s"])]
        rows = [{"Dispatcher": D.friendly(r.policy),
                 "Measure": "share starved" if r.metric.startswith("starved") else "total delay",
                 "Change vs FCFS": pct(r.ratio),
                 "95% interval": f"{pct(r.ratio_ci95_lo)} to {pct(r.ratio_ci95_hi)}",
                 "Clear difference?": "yes" if r.holm_p < 0.05 else "no"} for r in cmp.itertuples()]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption(f"Change = stored ratio (dispatcher ÷ FCFS) − 1. \"Clear difference\" = Holm-corrected "
                       f"p < 0.05, as stored in `{_rel(cmp_file)}`. A positive change in share starved means "
                       "more trains starved than under FCFS.")
        else:
            st.caption(f"No stored comparison with FCFS at τ = {tau} min in this experiment; try 20 min.")

    st.header("How long individual trains waited")
    tt = _train_rows(src)
    if tt.empty:
        missing("The per-train tables")
        return
    groups = [g for g in df["group"] if g in set(tt["group"])]
    default = [g for g in ("fcfs_entry_time", "heur_t20" if src.startswith("P5 ") else "v2_fair") if g in groups]
    sel = st.multiselect("Dispatchers to compare (up to four)", groups, default=default, max_selections=4,
                         format_func=D.friendly)
    fig = go.Figure()
    for k, g in enumerate(sel):
        sub = tt[tt["group"] == g]
        fig.add_trace(go.Histogram(x=sub["max_spell_s"] / 60, name=D.friendly(g), marker_color=T.SERIES[k],
                                   nbinsx=60, marker_line=dict(color=T.PANEL, width=1), opacity=0.8))
    fig.add_vline(x=tau, line_dash="dot", line_color=T.MUTED, annotation_text=f"τ = {tau} min",
                  annotation_font_color=T.MUTED)
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.1, x=0))
    fig.update_xaxes(title="each train's longest single wait (minutes)")
    fig.update_yaxes(title="number of trains (all test scenarios)")
    show(fig, 400)
    st.caption("Trains right of the dotted line were starved. Every train of every test scenario (and seed) is "
               f"counted once. Sources: `{_rel(D.BASELINE_TRAIN_TABLE)}` (existing dispatchers) and "
               "`results/runs/p5/` (fairness methods).")


# ------------------------------------------------------------------ 4 unreliable data
def unreliable_data() -> None:
    page("Unreliable data",
         "In this stage the dispatcher no longer sees the line directly: it learns where trains are from messages, "
         "and those messages can arrive late, get lost, arrive out of order or arrive twice. The trains themselves "
         "always move correctly, and a guard still blocks every unsafe move. Does bad data make the dispatcher "
         "less fair?")
    f = D.SUMMARY_FILES["P6 observation faults (E5), test"]
    if not f.exists():
        missing("The P6 summary")
        return
    df = _csv(str(f))
    note(_rel(f))
    c1, c2 = st.columns(2)
    measure = c1.radio("Measure", ["starved_1200", "total_delay_s"], horizontal=True,
                       format_func=lambda m: "share of trains starved (> 20 min)" if m == "starved_1200"
                       else "total delay (hours)")
    mode = c2.radio("What the dispatcher does with the messages", ["naive", "estimator"], horizontal=True,
                    format_func=lambda m: "trusts every message" if m == "naive"
                    else "uses an estimator to clean them up")
    scale = 3600 if measure == "total_delay_s" else 1
    by = df.set_index("group")
    policies = ["fcfs", "r7", "rl"] + (["age"] if mode == "estimator" else [])
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, subplot_titles=[t for _, t, _ in D.FAULT_TYPES],
                        horizontal_spacing=0.03)
    for col, (_, _, levels) in enumerate(D.FAULT_TYPES, start=1):
        for p in policies:
            base = f"{p}|estimator|none" if p == "age" else f"{p}|oracle|none"
            keys = [base] + [f"{p}|{mode}|{lv}" for lv in levels]
            keys = [k for k in keys if k in by.index]
            sub = by.loc[keys]
            xs = ["none"] + [SHORT_LEVEL[k.split("|")[2]] for k in keys[1:]]
            fig.add_trace(go.Scatter(
                x=xs, y=sub[measure] / scale, mode="lines+markers", name=D.P6_POLICY[p], legendgroup=p,
                showlegend=col == 1, line=dict(color=P6_COLOR[p], width=2), marker=dict(size=9),
                error_y=dict(type="data", symmetric=False, array=(sub[f"{measure}_ci95_hi"] - sub[measure]) / scale,
                             arrayminus=(sub[measure] - sub[f"{measure}_ci95_lo"]) / scale, thickness=1,
                             color=P6_COLOR[p]),
                hovertemplate=f"{D.P6_POLICY[p]}<br>%{{x}}: %{{y:.3~f}}<extra></extra>"), row=1, col=col)
    fig.update_yaxes(title_text="share starved (> 20 min)" if scale == 1 else "total delay (hours)", row=1, col=1)
    fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
    show(fig, 440)
    st.markdown("**How to read it.** Each panel adds one kind of fault, getting worse from left to right. "
                "If a line climbs, that fault hurts. Compare the two measures: total delay climbs steeply "
                "(up to +52% with messages 120 s late), while the share of starved trains rises only a few "
                "percent. Bad data makes every train later; it does not single out a few. The age-aware RL "
                "(estimator view only) is the exception that does badly.")

    st.header("The pre-registered test, in plain words")
    cf = D.COMPARISON_FILES["P6 (G2) primary: naive view vs oracle"]
    if cf.exists():
        cmp = _csv(str(cf))
        rows = [{"Dispatcher": D.P6_POLICY.get(r.policy_group, r.policy_group),
                 "Fault (worst level)": D.P6_LEVEL.get(r.policy.split("|")[2], r.policy),
                 "Change in share starved": pct(r.ratio),
                 "95% interval": f"{pct(r.ratio_ci95_lo)} to {pct(r.ratio_ci95_hi)}",
                 "Clear increase?": "yes" if bool(r.significant_increase) else "no",
                 "Counts as harm (≥ +10%)?": "yes" if bool(r.harm) else "no"} for r in cmp.itertuples()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(f"Each row compares the dispatcher trusting every message at the fault's worst level with the "
                   f"same dispatcher seeing the true positions. Source: `{_rel(cf)}`. Six of twelve increases are "
                   "clear, none reaches the +10% harm size, so the verdict is \"partly supported\".")


# ------------------------------------------------------------------ 5 live streaming
def _live_panel() -> None:
    if not L.broker_up():
        st.markdown('<p><span class="fr-pulse off"></span><b>Broker not running.</b> Start it with '
                    '<code>docker compose -f docker/kafka-compose.yml up -d</code>; this panel notices within two '
                    'seconds.</p>', unsafe_allow_html=True)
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
    lt = snap["latest"] or {}
    if busy:
        clock = f" Its simulated clock is at **{hms(lt['t'])}**." if isinstance(lt.get("t"), int) else ""
        st.markdown(f'<p><span class="fr-pulse"></span><b>A run is streaming now:</b> '
                    f'<code>{lt.get("run", "?")}</code>.</p>', unsafe_allow_html=True)
        if clock:
            st.markdown(clock)
    else:
        st.markdown('<p><span class="fr-pulse off"></span><b>Broker up, nothing streaming right now.</b> To see '
                    'traffic, run <code>python -m experiments.p7_stream demo</code> in a terminal (about 20 s per '
                    'run; it writes no result files).</p>', unsafe_allow_html=True)
    m = st.columns(3)
    m[0].metric("Messages per second, line → fault stage", f"{rates.get(topics[0], 0):.0f}")
    m[1].metric("Messages per second, fault stage → dispatcher", f"{rates.get(topics[1], 0):.0f}")
    m[2].metric("Messages stored on the line topic", f"{snap['offsets'].get(topics[0]) or 0:,}")
    if len(hist) > 2:
        xs = [h["t"] - hist[-1]["t"] for h in list(hist)[1:]]
        fig = go.Figure()
        for k, (t, name) in enumerate(zip(topics, ("line → fault stage", "fault stage → dispatcher"))):
            ys = [max(0.0, ((b["offsets"][t] or 0) - (a["offsets"][t] or 0)) / max(1e-6, b["t"] - a["t"]))
                  for a, b in zip(list(hist)[:-1], list(hist)[1:])]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name, line=dict(color=T.SERIES[k], width=2)))
        fig.update_xaxes(title="seconds ago")
        fig.update_yaxes(title="messages per second", rangemode="tozero")
        fig.update_layout(legend=dict(orientation="h", y=1.15, x=0))
        show(fig, 240)


def live_streaming() -> None:
    page("Live streaming",
         "An engineering check, not a research result. The fault experiment was rebuilt on Apache Kafka, the kind "
         "of message system a real control centre might use, to confirm that streaming the messages gives exactly "
         "the same results as the in-memory simulation.")
    note("results/p7/")
    st.markdown("**How messages flow:** simulator (the trains) → Kafka topic `fairrail.line.v1` → **fault stage** "
                "(delays, drops, reorders or duplicates messages) → topic `fairrail.observed.v1` → the dispatcher's "
                "view of the line → the dispatcher's decision → back to the simulator.")
    f = D.STREAM_FILES
    if f["checks"].exists():
        ck = D.read_json(f["checks"])
        m = st.columns(4)
        m[0].metric("E6 checks", "pass" if ck.get("pass") else "FAIL")
        m[1].metric("Runs without faults identical", f"{ck['zero_fault_streamed_equals_inprocess']} of "
                                                     f"{ck['zero_fault_runs']}")
        m[2].metric("Runs with faults identical", f"{ck['faulted_streamed_equals_inprocess']} of "
                                                  f"{ck['faulted_runs']}")
        m[3].metric("Replays identical", f"{ck['closed_loop_replay_identical']} of {ck['runs']}")
        st.caption("\"Identical\" means the streamed run produced byte-for-byte the same record of train movements "
                   "as the in-memory run. Validation scenarios only.")

    st.header("The broker, live")
    st.markdown("This panel reads the Kafka broker every two seconds: whether it is running, how many messages "
                "per second pass through each topic, and which run is streaming. It only reads; it never sends "
                "anything. It is quiet unless a streaming run is in progress.")
    live = st.toggle("Watch the broker", value=True, help="Reads offsets only; never writes to the broker.")
    if live:
        st.fragment(run_every=2.0)(_live_panel)()
    else:
        st.caption("Monitor paused.")

    if not f["runs"].exists():
        missing("The E6 run file `results/p7/e6_runs.csv`")
        return
    runs = _csv(str(f["runs"]))
    with st.expander("Speed of the pipeline (wall clock, one laptop)"):
        fig = go.Figure()
        for k, (c, name) in enumerate((("st_rt_ms_p50", "round trip, typical"), ("st_rt_ms_p95", "round trip, slow (95th pct)"),
                                       ("st_transport_ms_p95", "one message, slow (95th pct)"))):
            fig.add_trace(go.Box(y=runs[c], name=name, marker_color=T.SERIES[k], boxpoints="all", jitter=0.45,
                                 pointpos=0, line=dict(width=1)))
        fig.update_yaxes(title="milliseconds")
        fig.update_layout(showlegend=False)
        show(fig, 340)
        st.caption("A round trip is one exchange between the dispatcher and the line through Kafka. A streamed run "
                   "takes about 11 times longer than the in-memory run (25.7 s against 2.4 s, median).")


# ------------------------------------------------------------------ 6 raw data
def raw_data() -> None:
    page("Raw data", "The stored result files exactly as they are, for checking any number shown elsewhere. "
         "Column names are the files' own; see `docs/definitions.md` for each metric.")
    kinds = {"Every run": D.RUN_FILES, "Averages with 95% intervals": D.SUMMARY_FILES,
             "Statistical comparisons": D.COMPARISON_FILES,
             "Streaming check (E6)": {"E6 streamed runs": D.STREAM_FILES["runs"],
                                      "E6 load test": D.STREAM_FILES["load"]}}
    c1, c2 = st.columns(2)
    k = c1.radio("Kind of file", list(kinds))
    files = D.available(kinds[k])
    if not files:
        note()
        missing("This file")
        return
    src = c2.selectbox("File", list(files))
    note(_rel(files[src]))
    df = _csv(str(files[src]))
    view = df
    if "policy" in df:
        pols = st.multiselect("Show only these policies (all if empty)",
                              sorted(df["policy"].dropna().astype(str).unique()))
        if pols:
            view = df[df["policy"].astype(str).isin(pols)]
    m = st.columns(3)
    m[0].metric("Rows shown", len(view))
    if "status" in view:
        m[1].metric("Runs that did not complete", int((view["status"] != "completed").sum()))
    if "n_unfinished" in view:
        m[2].metric("Unfinished trains", int(view["n_unfinished"].sum()))
    st.dataframe(view, width="stretch", hide_index=True)


PAGES = dict(zip(VIEWS, (overview, watch_a_run, fairness_vs_delay, unreliable_data, live_streaming, raw_data)))

with st.sidebar:
    st.markdown("## FAIR-Rail")
    st.caption(f"**{D.LABEL}.** A study of fairness in train dispatching on the Konkan corridor. Read-only: this "
               "app only displays stored results.")
    slugs = {v.lower().replace(" ", "-"): k for k, v in enumerate(VIEWS)}   # e.g. ?page=unreliable-data
    choice = st.radio("Page", VIEWS, index=slugs.get(str(st.query_params.get("page", "")).lower(), 0))
    st.markdown("---")
    st.caption("Start with **Overview**. Full write-up: `docs/FAIR-Rail_Project_Report.pdf`.")

PAGES[choice]()
