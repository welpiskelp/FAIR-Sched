"""FAIR-Rail, simple view: one scenario, one run per page, read-only.

    streamlit run ui/simple_app.py

Four pages: Timetable generator, Q-learning RL (baseline), Fairness RL v2,
Kafka. Each shows ONE stored run (seed 0, scenario test-000; Kafka: the E6
run on val-000, since E6 used validation scenarios only). "Q-learning RL" is
the tabular Q-learning dispatcher of Khadilkar (2018), stored as
``khadilkar_rl_s0``. Every value is read from a stored file; nothing is
re-simulated. Separate from the full results UI (ui/app.py).
Simulation, synthetic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import theme as T  # noqa: E402
from src.ui import data as D  # noqa: E402
from src.ui import live as L  # noqa: E402

RES = D.RES
SCENARIO = "test-000"
SCENARIO_FILE = RES / "p2" / "scenarios" / f"{SCENARIO}.json"
RUNS = {
    "Q-learning RL": dict(trace=RES / "runs" / "p3" / "khadilkar_rl_s0" / f"{SCENARIO}.jsonl.gz",
                          table=D.BASELINE_TRAIN_TABLE, policy="khadilkar_rl_s0", config="study"),
    "Fairness RL v2": dict(trace=RES / "runs" / "p5" / "rl_v2_fair_l0.25_t20_0" / f"{SCENARIO}.jsonl.gz",
                           table=RES / "runs" / "p5" / "p5b_test_tables.csv.gz", policy="rl:v2_fair_l0.25_t20:0"),
}
KAFKA_RUN = dict(policy="rl:v2_fair_l0.25_t20:0", mode="estimator", level="none", scenario="val-000")
PAGES = ["Timetable generator", "Q-learning RL (baseline)", "Fairness RL v2", "Kafka"]

st.set_page_config(page_title="FAIR-Rail, simple view (simulation, synthetic)", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)


def show(fig: go.Figure, height: int) -> None:
    fig.update_layout(template=T.TEMPLATE, height=height)
    st.plotly_chart(fig, width="stretch", theme=None)


def source(*paths: Path) -> None:
    files = ", ".join(f"`{p.relative_to(D.ROOT).as_posix()}`" for p in paths)
    st.caption(f"**{D.LABEL}.** Read from {files}.")


def hours(s: float) -> str:
    return f"{s / 3600:.1f} h"


def clock(s: int) -> str:
    return f"day {s // 86400 + 1}, {s % 86400 // 3600:02d}:{s % 3600 // 60:02d}"


@st.cache_data
def scenario() -> dict:
    return json.loads(SCENARIO_FILE.read_text(encoding="utf-8"))


@st.cache_data
def train_table(name: str) -> pd.DataFrame:
    r = RUNS[name]
    df = pd.read_csv(r["table"])
    df = df[(df["policy"] == r["policy"]) & (df["scenario"] == SCENARIO)]
    return df[df["config"] == r["config"]] if "config" in r else df


@st.cache_data
def run_figure(name: str) -> go.Figure:
    _, events, _, _ = D.read_trace(RUNS[name]["trace"])
    pts = D.time_station_points(events)
    stations = D.station_order(events)
    idx = {s: k for k, s in enumerate(stations)}
    starved = set(train_table(name).query("starved_1200 == True")["train"].astype(int))
    fig = go.Figure()
    for flag, color, label in ((False, T.STEEL, "other trains"), (True, T.POLICY_HOLD, "starved (one wait > 20 min)")):
        first = True
        for tr, p in pts.groupby("train"):
            if (int(tr) in starved) != flag:
                continue
            fig.add_trace(go.Scatter(x=p["t_s"] / 3600, y=p["station"].map(idx), mode="lines", name=label,
                                     legendgroup=label, showlegend=first, line=dict(color=color, width=1.4 if flag else 1),
                                     hovertemplate=f"Train {tr}<br>%{{x:.1f}} h<extra></extra>"))
            first = False
    ticks = list(range(0, len(stations), 6))
    fig.update_xaxes(title="simulated time (hours)")
    fig.update_yaxes(title="station", tickvals=ticks, ticktext=[stations[k] for k in ticks])
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0), margin=dict(l=60, r=10, t=30, b=40))
    return fig


def run_numbers(name: str) -> dict:
    t = train_table(name)
    return {"Trains": len(t),
            "Finished": int((t["status"] == "finished").sum()),
            "Starved (> 20 min)": int(t["starved_1200"].sum()),
            "Longest single wait": f"{t['max_spell_s'].max() / 60:.0f} min",
            "Total waiting": hours(t["W_s"].sum())}


def run_page(name: str, title: str, lede: str) -> None:
    st.title(title)
    st.markdown(f'<p class="fr-lede">{lede}</p>', unsafe_allow_html=True)
    for col, (k, v) in zip(st.columns(5), run_numbers(name).items()):
        col.metric(k, v)
    show(run_figure(name), 520)
    st.caption("Each line is one train's journey; a flat stretch is a train standing still. "
               f"Scenario {SCENARIO}, seed 0.")
    source(RUNS[name]["trace"], RUNS[name]["table"])


# ------------------------------------------------------------------ pages
@st.cache_data
def base_network() -> dict:
    """The Konkan timetable as the simulator sees it (read-only input data)."""
    from src.data.network import build_network
    return build_network()


def planned_paths(net: dict) -> pd.DataFrame:
    """Each train's journey if it had the line to itself (minimum halts and run
    times from the timetable), starting at this day's release time."""
    rows = []
    for tr in net["trains"]:
        t = int(tr["entry_s"])
        for j, s in enumerate(tr["stations"]):
            rows.append({"train": tr["id"], "station": s, "t_h": t / 3600})
            t += int(tr["halt_s"][j])
            rows.append({"train": tr["id"], "station": s, "t_h": t / 3600})
            if j < len(tr["run_s"]):
                t += int(tr["run_s"][j])
    return pd.DataFrame(rows)


def step_card(col, n: int, title: str, value: str, text: str) -> None:
    with col.container(border=True):
        st.markdown(f"**Step {n}. {title}**")
        st.markdown(f'<p class="fr-verdict">{value}</p>', unsafe_allow_html=True)
        st.caption(text)


def generator_page() -> None:
    from src.data.scenarios import apply_scenario
    sc = scenario()
    base = base_network()
    day, _ = apply_scenario(base, sc)
    sr, cl = sc["station_reduction"], sc["section_closure"]
    late = {int(k): v / 60 for k, v in sc["initial_delay_s"].items()}

    st.title("Timetable generator")
    st.markdown('<p class="fr-lede">The real Konkan timetable is a <b>plan</b>: when each of the 81 trains should '
                'start and how long it needs. Real days never go to plan. The generator turns the plan into a '
                '<b>test day with bad luck</b> by rolling dice for four kinds of trouble. The dice are seeded, so the '
                f'same seed always gives the same day. This is day <b>{SCENARIO}</b> (seed {sc["seed"]}); every '
                'dispatcher is tested on exactly this day.</p>', unsafe_allow_html=True)

    c = st.columns(4)
    step_card(c[0], 1, "Busier line", f"x{sc['compression']:.2f}",
              f"Start times squeezed to {sc['compression']:.0%} of their spacing: more trains on the line at once.")
    step_card(c[1], 2, "Late starters", f"{len(late)} of {len(sc['entry_s'])} trains",
              f"Each train had a {sc['delay_prob']:.0%} chance of starting late; the delay is random (about "
              "15 min on average, at most 90).")
    step_card(c[2], 3, "Station loses a track", sr["resource"],
              f"{sr['from_capacity']} → {sr['capacity']} tracks for {(sr['end_s'] - sr['start_s']) // 60} min: "
              "fewer places for trains to wait or pass.")
    step_card(c[3], 4, "Track section closed", cl["resource"].replace("|", " – "),
              f"Closed for {(cl['end_s'] - cl['start_s']) // 60} min: no train can use that stretch.")

    # 1 + 2: when trains start, and who starts late
    a, b = st.columns([1.4, 1])
    with a:
        st.subheader("When trains start: plan vs this day")
        plan_h = pd.Series([tr["entry_s"] / 3600 for tr in base["trains"]])
        day_h = pd.Series([tr["entry_s"] / 3600 for tr in day["trains"]])
        bins = dict(start=0, end=max(plan_h.max(), day_h.max()) + 2, size=2)
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=plan_h, xbins=bins, name="timetable plan", marker_color=T.STEEL))
        fig.add_trace(go.Histogram(x=day_h, xbins=bins, name="this day", marker_color=T.SERIES[0]))
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0), bargap=0.15, bargroupgap=0.05)
        fig.update_xaxes(title="hour the train starts (2-hour bins)")
        fig.update_yaxes(title="trains starting")
        show(fig, 330)
        st.caption(f"Steps 1 and 2: the plan spreads starts over {plan_h.max() - plan_h.min():.0f} h; this day "
                   f"packs them into {day_h.max() - day_h.min():.0f} h, so trains meet more often.")
    with b:
        st.subheader("Who starts late")
        ld = pd.Series(late).sort_values()
        fig = go.Figure(go.Bar(x=ld.values, y=[f"train {t}" for t in ld.index], orientation="h",
                               marker_color=T.POLICY_HOLD, text=[f"{v:.0f}" for v in ld.values],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.0f} min late<extra></extra>"))
        fig.update_xaxes(title="minutes late at the start")
        fig.update_yaxes(tickfont=dict(size=10))
        fig.update_layout(margin=dict(l=80, r=30, t=10, b=40))
        show(fig, 330)
        st.caption(f"Step 2: {len(late)} trains, from {ld.min():.0f} to {ld.max():.0f} min late.")

    # 3 + 4: where and when the trouble hits
    st.subheader("Where and when the trouble hits")
    stations = [s for s, _ in base["stations"]]
    idx = {s: k for k, s in enumerate(stations)}
    paths = planned_paths(day)
    s_i = idx[sr["resource"]]
    a_, b_ = sorted(idx[x] for x in cl["resource"].split("|"))
    boxes = [  # (resource range on the line, time window): what a planned trip must cross to be hit
        (s_i, s_i, sr, T.SERIES[2], f"{sr['resource']} loses a track"),
        (a_, b_, cl, T.SERIES[3], f"{cl['resource'].replace('|', '–')} closed"),
    ]

    def hits(p: pd.DataFrame) -> bool:
        ys, ts = p["station"].map(idx).to_numpy(), p["t_h"].to_numpy()
        for k in range(len(ys) - 1):
            y0, y1, t0, t1 = min(ys[k], ys[k + 1]), max(ys[k], ys[k + 1]), ts[k], ts[k + 1]
            for lo, hi, r, *_ in boxes:
                in_time = t0 <= r["end_s"] / 3600 and t1 >= r["start_s"] / 3600
                on_line = (y0 <= lo <= y1) if lo == hi else (y0 < hi and y1 > lo)   # station / section
                if in_time and on_line:
                    return True
        return False

    hit = {tr for tr, p in paths.groupby("train") if hits(p)}
    fig = go.Figure()
    shown = set()
    for tr, p in paths.groupby("train"):
        on = tr in hit
        name = "planned trip runs into trouble" if on else "planned trip, clear"
        fig.add_trace(go.Scatter(x=p["t_h"], y=p["station"].map(idx), mode="lines", name=name, legendgroup=name,
                                 showlegend=name not in shown,
                                 line=dict(color=T.POLICY_HOLD if on else T.STEEL, width=2 if on else 1),
                                 opacity=1 if on else 0.45,
                                 hovertemplate=f"Train {tr}<br>%{{x:.1f}} h<extra></extra>"))
        shown.add(name)
    for lo, hi, r, color, label in boxes:
        x0, x1, y0, y1 = r["start_s"] / 3600, r["end_s"] / 3600, lo - 1.2, hi + 1.2
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=color, opacity=0.35,
                      line=dict(color=color, width=2), layer="above")
        fig.add_annotation(x=x1, y=y1, text=f"<b>{label}</b><br>{clock(r['start_s'])}–{clock(r['end_s'])[-5:]}",
                           xanchor="left", yanchor="bottom", showarrow=False, font=dict(color=color, size=12),
                           bgcolor=T.PANEL, borderpad=3)
    ticks = list(range(0, len(stations), 6))
    fig.update_xaxes(title="time (hours)")
    fig.update_yaxes(title="station along the line", tickvals=ticks, ticktext=[stations[k] for k in ticks])
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0))
    show(fig, 520)
    st.caption(f"Each line is one train's planned trip if it had the whole line to itself (time runs right; up and "
               f"down trains go opposite ways). Wherever lines cross, two trains want the same single track. The "
               f"coloured boxes are steps 3 and 4: {len(hit)} of {len(day['trains'])} trains (amber) are planned to "
               "pass through one while it is in force. Sorting all of this out is the dispatcher's job.")
    source(SCENARIO_FILE, D.ROOT / "data" / "Konkan")


def baseline_page() -> None:
    run_page("Q-learning RL", "Q-learning RL (baseline)",
             "The baseline dispatcher: tabular Q-learning (Khadilkar, 2018). Each train asks a learned table "
             "\"move or wait?\". Here it dispatches the generated day.")


def fairness_page() -> None:
    run_page("Fairness RL v2", "Fairness RL v2",
             "A neural-network dispatcher trained to cut delay <b>and</b> long waits, warm-started by copying "
             "first-come-first-served. Same day as the baseline.")
    st.subheader("Against the baseline, same day")
    a, b = run_numbers("Q-learning RL"), run_numbers("Fairness RL v2")
    st.dataframe(pd.DataFrame({"Measure": list(a), "Q-learning RL": [str(v) for v in a.values()],
                               "Fairness RL v2": [str(v) for v in b.values()]}),
                 hide_index=True, width="stretch")
    st.caption("One day only, so this is an illustration, not a test; the study's verdicts use 40 days.")


def _flow(text_color: str, box: str, edge: str, accent: str) -> str:
    """The two set-ups side by side, as a Graphviz DOT string."""
    node = f'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 fontcolor="{text_color}" ' \
           f'color="{edge}" fillcolor="{box}" margin="0.15,0.08"]'
    return f"""digraph G {{
      rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
      {node}
      edge [color="{edge}" fontname="Helvetica" fontsize=10 fontcolor="{text_color}"];
      subgraph cluster_a {{ label="Without Kafka: one program"; fontcolor="{text_color}"; color="{edge}"; style=dashed;
        a1 [label="Trains\n(simulator)"]; a2 [label="Dispatcher"];
        a1 -> a2 [label="direct\nfunction call"]; a2 -> a1; }}
      subgraph cluster_b {{ label="With Kafka: separate programs talking through a message system";
        fontcolor="{text_color}"; color="{accent}";
        b1 [label="Trains\n(simulator)"]; k1 [label="Kafka\nline topic" fillcolor="{accent}" fontcolor="#0e1b20"];
        f [label="Fault stage\n(late, lost,\nshuffled, doubled)"];
        k2 [label="Kafka\nobserved topic" fillcolor="{accent}" fontcolor="#0e1b20"]; b2 [label="Dispatcher"];
        b1 -> k1 -> f -> k2 -> b2; b2 -> b1 [label="decision" constraint=false]; }}
    }}"""


def kafka_page() -> None:
    st.title("Kafka: running it like a real system")
    st.markdown('<p class="fr-lede">In the study, the trains and the dispatcher lived inside one program and '
                'talked by direct function calls. A real railway is not like that: trains, signals and the control '
                'room are separate systems that send each other <b>messages</b>. Here we rebuilt the same run on '
                '<b>Apache Kafka</b>, a message system widely used in industry for live data, to show the method works in '
                'that set-up too.</p>', unsafe_allow_html=True)
    st.graphviz_chart(_flow(T.TEXT, T.SURFACE, T.STEEL, T.RUNNING), width="stretch")

    f, fl = D.STREAM_FILES["runs"], D.STREAM_FILES["load"]
    df = pd.read_csv(f)
    r = df[(df["policy"] == KAFKA_RUN["policy"]) & (df["mode"] == KAFKA_RUN["mode"])
           & (df["level"] == KAFKA_RUN["level"]) & (df["scenario"] == KAFKA_RUN["scenario"])].iloc[0]
    load = pd.read_csv(fl)
    lead = load[load["tag"].astype(str).str.startswith("concurrent")]
    rate = lead.groupby("concurrency")["records_per_s"].max()

    st.header("Why this is better")
    gains = [
        ("Same answer, nothing lost",
         "yes, identical" if r["equal_inprocess"] else "NO",
         "Sent as messages, the run gave exactly the same train movements, byte for byte, as the plain program. "
         "Moving to Kafka changed no result."),
        ("Realistic, testable messages", "in between",
         "Bad data is created by a separate program sitting between the trains and the dispatcher, just as a real "
         "radio or network would sit there. This lets us test late, lost, shuffled and doubled messages honestly."),
        ("Every message is kept", "replay: identical" if (r["stage_replay_ok"] and r["loop_replay_ok"]) else "replay: NO",
         f"Kafka stores all {int(r['st_line_records']):,} messages, like a flight recorder. Playing them back "
         "reproduced the run exactly, so any incident can be re-examined later."),
        ("Grows with more work", f"{rate.get(4, float('nan')) / rate.get(1, float('nan')):.1f}x messages",
         f"4 simulations at once pushed {rate.get(4, float('nan')):,.0f} messages per second through, against "
         f"{rate.get(1, float('nan')):,.0f} for one, and all {int(lead['equal_inprocess'].sum())} of {len(lead)} parallel runs still "
         "matched exactly. Because the parts only exchange messages, each could run on its own machine."),
    ]
    for c, (title, value, text) in zip(st.columns(4), gains):
        with c.container(border=True):
            st.metric(title, value)
            st.markdown(text)

    st.subheader("More runs at once, more messages through, same answers")
    ok = lead.groupby("concurrency")["equal_inprocess"].agg(["sum", "count"])
    fig = go.Figure(go.Bar(
        x=[f"{int(c)} run{'s' if c > 1 else ''} at once" for c in rate.index], y=rate.values,
        marker_color=T.RUNNING, text=[f"{v:,.0f} msg/s<br>{int(ok.loc[c, 'sum'])} of {int(ok.loc[c, 'count'])} identical"
                                      for c, v in rate.items()],
        textposition="outside", cliponaxis=False, hovertemplate="%{x}: %{y:,.0f} messages per second<extra></extra>"))
    fig.update_yaxes(title="messages per second through Kafka", rangemode="tozero")
    fig.update_layout(margin=dict(l=70, r=20, t=40, b=40))
    show(fig, 340)
    st.caption("Load test on one laptop: the same day streamed by 1, 2 and 4 simulations at the same time. Kafka "
               "carried more messages as work was added, and every run still matched the plain program exactly.")

    st.header("What it costs")
    m = st.columns(3)
    m[0].metric("Time for this run", f"{r['wall_s_stream']:.0f} s", f"{r['wall_s_inprocess']:.0f} s without Kafka",
                delta_color="off")
    m[1].metric("Typical message round trip", f"{r['st_rt_ms_p50']:.1f} ms")
    m[2].metric("Slow round trip (95th percentile)", f"{r['st_rt_ms_p95']:.1f} ms")
    st.markdown("**In plain words:** Kafka does **not** make the dispatcher fairer or faster, and the run takes "
                "longer because every message travels through the message system. What it buys is a set-up that "
                "looks like a real deployment, keeps a full record, and still gives exactly the same answer. "
                "A typical message takes about 2 ms; the extra time comes from the many hops, not from slow messages.")
    st.caption(f"One stored run: Fairness RL v2 on scenario {KAFKA_RUN['scenario']}, no faults (the Kafka check used "
               "validation days only). Load figures: one laptop, one broker in Docker.")
    up = L.broker_up()
    st.markdown(f'<p><span class="fr-pulse{"" if up else " off"}"></span><b>Kafka broker '
                f'{"running" if up else "not running"} on this machine now.</b></p>', unsafe_allow_html=True)
    source(f, fl)


VIEW = dict(zip(PAGES, (generator_page, baseline_page, fairness_page, kafka_page)))
with st.sidebar:
    st.markdown("## FAIR-Rail")
    st.caption(f"**{D.LABEL}.** Simple view: one day, one run each. Read-only.")
    choice = st.radio("Page", PAGES)
    st.markdown("---")
    st.caption("Full results: `streamlit run ui/app.py`")
VIEW[choice]()
