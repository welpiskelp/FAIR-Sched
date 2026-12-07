"""Build the illustrated FAIR-Rail report (PDF) from the figure notebook's output.

    python experiments/build_figure_report.py            # use the figures already in docs/figures/
    python experiments/build_figure_report.py --execute  # first re-run notebooks/report_figures.ipynb

Inputs (read-only): docs/figures/manifest.json and the PNG figures written by
notebooks/report_figures.ipynb, plus the stored summary tables under results/.
Output: docs/FAIR-Rail_Illustrated_Report.pdf

Every number in a table is read from a stored result file; the narrative text
restates findings recorded in the gate reports (docs/g0_report.md ... docs/p7_report.md).
Needs reportlab (and nbformat/nbclient/ipykernel for --execute).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
R = ROOT / "results"
OUT = ROOT / "docs" / "FAIR-Rail_Illustrated_Report.pdf"
NOTEBOOK = ROOT / "notebooks" / "report_figures.ipynb"

# ---------------------------------------------------------------- fonts & colours
_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(_TTF / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(_TTF / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(_TTF / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(_TTF / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
pdfmetrics.registerFont(TTFont("DVM", str(_TTF / "DejaVuSansMono.ttf")))

INK, INK2, RULE = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#d9d9d9")
BLUE, PALE = colors.HexColor("#1757ac"), colors.HexColor("#f4f8fd")
GOOD, WARN, CRIT = colors.HexColor("#0aac23"), colors.HexColor("#fbb315"), colors.HexColor("#dc3c3d")

ST = {
    "body": ParagraphStyle("body", fontName="DV", fontSize=9, leading=13.2, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="DV", fontSize=7.6, leading=10.4, textColor=INK2),
    "cap": ParagraphStyle("cap", fontName="DV", fontSize=7.8, leading=10.8, textColor=INK, spaceBefore=3,
                          spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, textColor=BLUE, spaceBefore=4,
                         spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=11, leading=14, textColor=INK, spaceBefore=8,
                         spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=9.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=7.6, leading=9.8, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="DV", bulletFontName="DV", fontSize=9, leading=13, textColor=INK, leftIndent=11,
                             bulletIndent=2, spaceAfter=2.5),
    "boxt": ParagraphStyle("boxt", fontName="DV-B", fontSize=9, leading=12, textColor=INK, spaceAfter=2),
    "toc1": ParagraphStyle("toc1", fontName="DV", fontSize=9.5, leading=15, leftIndent=0),
    "cover_t": ParagraphStyle("ct", fontName="DV-B", fontSize=30, leading=36, textColor=BLUE),
    "cover_s": ParagraphStyle("cs", fontName="DV", fontSize=14, leading=19, textColor=INK),
    "cover_q": ParagraphStyle("cq", fontName="DV-I", fontSize=11, leading=15, textColor=INK),
    "center": ParagraphStyle("center", fontName="DV", fontSize=8, leading=11, textColor=INK2,
                             alignment=TA_CENTER),
}
PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
TEXT_W = PAGE_W - 2 * MARGIN


# ---------------------------------------------------------------- document
class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=20 * mm,
                         bottomMargin=17 * mm, title="FAIR-Rail: Illustrated Project Report",
                         author="FAIR-Rail project",
                         subject="Starvation and fairness in single-track train dispatching (simulation, synthetic)")
        frame = Frame(MARGIN, 17 * mm, TEXT_W, PAGE_H - 37 * mm, id="f", leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=_cover_bg),
                               PageTemplate("body", [frame], onPage=_decor)])

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == "h1":
            text = fl.getPlainText()
            key = "h1-%s" % self.seq.nextf("h1")
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=0)
            self.notify("TOCEntry", (0, text, self.page, key))


def _decor(c, doc):
    c.saveState()
    c.setStrokeColor(RULE); c.setLineWidth(0.5)
    c.line(MARGIN, PAGE_H - 13 * mm, PAGE_W - MARGIN, PAGE_H - 13 * mm)
    c.setFont("DV-B", 7.5); c.setFillColor(BLUE)
    c.drawString(MARGIN, PAGE_H - 11.5 * mm, "FAIR-Rail")
    c.setFont("DV", 7.5); c.setFillColor(INK2)
    c.drawString(MARGIN + 15 * mm, PAGE_H - 11.5 * mm, "Illustrated project report")
    c.drawRightString(PAGE_W - MARGIN, PAGE_H - 11.5 * mm, "Simulation, synthetic")
    c.line(MARGIN, 12 * mm, PAGE_W - MARGIN, 12 * mm)
    c.drawRightString(PAGE_W - MARGIN, 8.5 * mm, str(doc.page))
    c.drawString(MARGIN, 8.5 * mm, "Not a real signalling or control system.")
    c.restoreState()


def _cover_bg(c, doc):
    c.saveState()
    c.setFillColor(PALE); c.rect(0, PAGE_H - 95 * mm, PAGE_W, 95 * mm, stroke=0, fill=1)
    c.setFillColor(BLUE); c.rect(0, PAGE_H - 95 * mm, 6 * mm, 95 * mm, stroke=0, fill=1)
    c.setFont("DV", 7.5); c.setFillColor(INK2)
    c.drawString(MARGIN, 10 * mm, "Simulation study. Not a real signalling or control system. "
                                  "All scenarios and results: simulation, synthetic.")
    c.restoreState()


# ---------------------------------------------------------------- helpers
def P(text, style="body"):
    return Paragraph(text, ST[style])


def bullets(items):
    return [Paragraph(t, ST["bullet"], bulletText="•") for t in items]


def table(rows, widths, header=True, align_right_from=1, zebra=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, ST["cellb" if (header and i == 0) else "cell"])
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.6),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("LEFTPADDING", (0, 0), (-1, -1), 4),
             ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK2)]
    if header:
        style += [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if (i % 2 == 0):
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f7f7")))
    t.setStyle(TableStyle(style))
    return t


def callout(title, text, kind="info"):
    bar = {"pass": GOOD, "partly": WARN, "not": CRIT, "info": BLUE}[kind]
    icon = {"pass": "✓ ", "partly": "◐ ", "not": "✗ ", "info": ""}[kind]
    inner = [Paragraph(icon + title, ST["boxt"]), Paragraph(text, ST["body"])]
    t = Table([[inner]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fafafa")),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, bar), ("LEFTPADDING", (0, 0), (-1, -1), 9),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([Spacer(1, 3), t, Spacer(1, 7)])


class Figures:
    def __init__(self):
        man = json.loads((FIG / "manifest.json").read_text(encoding="utf-8"))
        self.items = {m["id"]: m for m in man["figures"]}
        self.num = {fid: i + 1 for i, fid in enumerate(self.items)}
        self.used = []

    def ref(self, fid):
        return f"Figure {self.num[fid]}"

    def __call__(self, fid, frac=None):
        m = self.items[fid]
        self.used.append(fid)
        path = FIG / f"{fid}.png"
        iw, ih = ImageReader(str(path)).getSize()
        frac = frac or (0.62 if m.get("width") == "half" else 1.0)
        w = TEXT_W * frac
        h = w * ih / iw
        max_h = PAGE_H * 0.55
        if h > max_h:
            w, h = w * max_h / h, max_h
        img = Image(str(path), width=w, height=h)
        img.hAlign = "CENTER"
        text = re.sub(r"\btau\b", "τ", m["caption"])
        text = re.sub(r"\blambda\b", "λ", text)
        title = re.sub(r"\blambda\b", "λ", m["title"])
        cap = Paragraph(f"<b>Figure {self.num[fid]}. {title}.</b> {text}", ST["cap"])
        return KeepTogether([Spacer(1, 4), img, cap])


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# ---------------------------------------------------------------- content
def build(story, F):
    s5 = pd.read_csv(R / "p5/test_summary.csv").set_index("group")
    s5b = pd.read_csv(R / "p5b/test_summary.csv").set_index("group")
    s6 = pd.read_csv(R / "p6/test_summary.csv").set_index("group")
    e6 = json.loads((R / "p7/e6_checks.json").read_text())
    g0 = json.loads((R / "p4/g0_decision.json").read_text())

    # ---------------- cover
    story += [Spacer(1, 18 * mm), P("FINAL YEAR PROJECT · ILLUSTRATED REPORT", "small"), Spacer(1, 4),
              P("FAIR-Rail", "cover_t"), Spacer(1, 2),
              P("Starvation and fairness in single-track train dispatching", "cover_s"), Spacer(1, 7),
              P("Do dispatch policies starve individual trains on a single-track corridor, and can that be "
                "reduced?", "cover_q"), Spacer(1, 5),
              P("Konkan corridor: 59 stations, 58 single-track sections, 81 analysed trains of equal priority. "
                "Phases P0-P7 with three pre-registered gates. Every figure in this report is drawn from the stored "
                "result files by <font face='DVM'>notebooks/report_figures.ipynb</font>.", "body"),
              Spacer(1, 16 * mm)]
    verdicts = [["Question", "Gate", "Verdict"],
                ["RQ1. Do FCFS, MDF and Q-learning RL treat equal-priority trains systematically differently?",
                 "G0", "<font color='#0a8a1f'><b>✓ Pass</b></font> (not fragile)"],
                ["RQ2. Does a waiting-history urgency term reduce tail delay and starvation at bounded cost?",
                 "G1 + P5b", "<font color='#b07800'><b>◐ Partly</b></font> by rule; "
                             "<font color='#c22d2e'><b>✗ not</b></font> in substance"],
                ["RQ3. Do unreliable observations make unfairness worse?", "G2",
                 "<font color='#b07800'><b>◐ Partly supported</b></font>"],
                ["E6. Does a Kafka-streamed run reproduce the in-process run?", "P7",
                 "<font color='#0a8a1f'><b>✓ Passes</b></font>"]]
    story += [table(verdicts, [TEXT_W * 0.6, TEXT_W * 0.12, TEXT_W * 0.28]), Spacer(1, 8)]
    story.append(F("fig01_findings_overview"))
    story += [P(f"Compiled {dt.date.today():%d %B %Y} from the project repository. Figures: "
                f"<font face='DVM'>docs/figures/</font> (PNG and vector PDF).", "small"),
              NextPageTemplate("body"), PageBreak()]

    # ---------------- contents
    toc = TableOfContents()
    toc.levelStyles = [ST["toc1"]]
    story += [P("Contents", "h2"), toc, PageBreak()]

    # ---------------- 1 summary
    story.append(P("1  Summary", "h1"))
    story.append(P(
        "FAIR-Rail studies whether dispatch policies <i>starve</i> individual trains - leave them waiting far "
        "longer than others - on a single-track railway, and whether that can be reduced. Everything runs in "
        "simulation on the Konkan corridor. The work was split into eight phases with three gates; at each gate "
        f"work stopped until a written report was approved, and every analysis rule was committed to git before "
        f"its data was seen ({F.ref('fig03_study_roadmap')}). Each test split was evaluated once per phase and "
        "every evaluation is logged. Null results were allowed to stand."))
    rows = [["Policy (40 test scenarios)", "Total delay per scenario (h)", "Starved, τ = 20 min",
             "Starved, τ = 30 min", "Train completion"]]
    for g, lab, src in [("fcfs_entry_time", "FCFS, entry-time tie-break (reference)", s5), ("mdf", "MDF", s5),
                        ("khadilkar_rl", "Q-learning RL (3 seeds)", s5), ("ppo", "Delay-only PPO (3 seeds)", s5),
                        ("heur_t20", "R7 urgency heuristic (τ = 20 setting)", s5),
                        ("rl_t20", "R8 fairness RL, P5 (3 seeds)", s5),
                        ("v2_fair", "R8 fairness RL v2, P5b (3 seeds)", s5b)]:
        r = src.loc[g]
        rows.append([lab, f"{r.total_delay_s / 3600:.1f}", f"{r.starved_1200:.3f}", f"{r.starved_1800:.3f}",
                     pct(r.completion)])
    story += [table(rows, [TEXT_W * 0.38] + [TEXT_W * 0.155] * 4),
              P("Starvation rate = share of trains with at least one waiting spell longer than τ. Total delay "
                "includes a 2 h penalty for each unfinished train (decision D8). Values read from "
                "<font face='DVM'>results/p5/test_summary.csv</font> and "
                "<font face='DVM'>results/p5b/test_summary.csv</font>.", "small"), Spacer(1, 6)]
    story.append(F("fig02_headline"))
    story.append(callout("Bottom line",
                         "On this corridor, unfairness among equal-priority trains is driven mainly by the single-track "
                         "infrastructure, not by the dispatch rule. Plain first-come-first-served (FCFS) could not be "
                         "beaten on starvation by an urgency heuristic or by reinforcement learning, and with the fixed "
                         "PPO budget RL never improved on a warm start that copied FCFS. Unreliable observations slow "
                         "the whole line far more than they deepen starvation. The safety machinery held throughout: "
                         "0 checker violations and 0 deadlocks in every study-configuration run.", "info"))

    # ---------------- 2 design
    story += [CondPageBreak(60 * mm), P("2  Study design", "h1")]
    story.append(P(
        "Three research questions are answered in stages. Stage 0 (P0-P4) builds and validates the data, simulator, "
        "metrics and baselines, then asks whether unfairness exists (RQ1, gate G0). Stage 1 (P5, P5b) tries to "
        "reduce it (RQ2, gate G1); stage 2 (P6) degrades the dispatcher's information (RQ3, gate G2); stage 3 (P7) "
        "is engineering only: a streaming pipeline and a results UI, with no research claim."))
    story.append(F("fig03_study_roadmap"))
    story.append(P(
        f"{F.ref('fig04_system_architecture')} shows how a single run is produced. A policy can only propose "
        "moves; the guard validates each one on the true state, including slot reservation and a gridlock check "
        "that together prevent deadlock (decision D4). Every run writes a seeded, replayable trace with its "
        "commit, configuration and input-file hashes. An independent checker, which never imports the simulator, "
        "validates each trace, and all metrics are computed from traces only."))
    story.append(F("fig04_system_architecture"))
    story.append(P("Cross-cutting rules applied in every phase:"))
    story += bullets([
        "<b>Determinism and provenance.</b> Every run is seeded; a replay gives a byte-identical trace.",
        "<b>No test leakage.</b> Test scenarios are never used for tuning; each test evaluation is logged with the "
        "SHA-256 of its protocol.",
        "<b>Paired design.</b> All policies run on identical scenarios and seeds, so comparisons are paired.",
        "<b>Honest reporting.</b> Unfinished trains stay in every metric; excluded trains are listed; null results "
        "stand; every change to a frozen decision is a dated deviation."])

    # ---------------- 3 data, simulator, scenarios
    story += [PageBreak(), P("3  Data, simulator and scenarios (P0-P2)", "h1")]
    story.append(P(
        "All inputs are the Konkan files in <font face='DVM'>data/Konkan/</font>, opened read-only (hashes "
        "identical before and after). The corridor is one linear line of 59 stations with 2-6 tracks each, joined by "
        "58 single-track sections; 85 trains are timetabled, all of priority 1. Four trains have a single record "
        "and never move; they are excluded and listed (D1), leaving 81 trains (41 up, 40 down)."))
    story.append(F("fig05_corridor_and_scenario_locations"))
    story.append(F("fig06_timetable_stringline"))
    story.append(P("<b>The MinRunTime finding (D2).</b> On 62.5% of section traversals the timetabled run time is "
                   "shorter than the stated minimum. The simulator therefore enforces the minimum run and halt times "
                   "and treats the timetable as desired times only. Delay is always measured against each train's "
                   f"free-flow time F<sub>i</sub>, never against the timetable ({F.ref('fig07_minruntime_finding')})."))
    story.append(F("fig07_minruntime_finding"))
    story.append(F("fig08_trip_lengths_and_conflicts"))
    story.append(P(
        "<b>Simulator and deadlock avoidance (P1, P2).</b> The event-driven simulator uses integer seconds (D5) so the "
        "30 s and 120 s latency faults of P6 can be represented. The E1 tests reproduce the baseline notebook "
        "exactly: without slot reservation, greedy dispatching on Konkan deadlocks in all 10 perturbed timetables; "
        "with it, never. On the 100 study scenarios the reservation rule alone still deadlocked 13-14 runs, so a "
        f"gridlock check was added (D4 revised, option B), bringing this to 0 ({F.ref('fig09_deadlock_avoidance')})."))
    story.append(F("fig09_deadlock_avoidance"))
    story.append(P(
        "<b>Reference schedule and scenarios.</b> A CP-SAT model produces a conflict-free reference schedule that "
        "passes the checker with 0 violations; it is a reference only. The study itself uses 100 seeded scenarios "
        "that compress release times and add initial delays, a station-capacity reduction and a section closure. "
        "Splits (40 train / 20 validation / 40 test) are held out by disruption location and by seed."))
    story.append(F("fig10_cpsat_reference"))
    story.append(F("fig11_scenario_parameters"))

    # ---------------- 4 metrics
    story += [PageBreak(), P("4  Measuring delay and starvation", "h1")]
    story.append(P(
        "All metrics read only a trace (frozen definitions v1.1). Each train's delay D<sub>i</sub> is its travel "
        "time minus its free-flow time, counted from its release; normalised delay d<sub>i</sub> divides by route "
        "length (s/section). A train's held time is split by the guard's reason code into physical, reservation, "
        "policy and disruption waiting. A <i>waiting spell</i> is an uninterrupted hold; a train is "
        "<i>starved</i> at threshold τ if any spell exceeds τ (20 min by default, also 10 and 30 min)."))
    defs = [["Term", "Definition"],
            ["Free-flow time F<sub>i</sub>", "Minimum halts plus rule-D2 run times: the train alone on the line."],
            ["Delay D<sub>i</sub>", "Travel time - F<sub>i</sub> from the release time; unfinished trains: accrued "
                                    "delay + 2 h penalty (D8)."],
            ["Normalised delay d<sub>i</sub>", "D<sub>i</sub> / n<sub>i</sub> (s per section). All fairness metrics "
                                               "use d<sub>i</sub>."],
            ["Denial (D6)", "A hold of a train that was ready and guard-feasible at the start of the epoch."],
            ["Starvation", "A waiting spell longer than τ (strict)."],
            ["Run metrics", "Total and mean delay, p95 and max d<sub>i</sub>, Gini of d<sub>i</sub>, direction gap, "
                            "worst-decile mean, share starved, max consecutive denials, completion."]]
    story += [table(defs, [TEXT_W * 0.25, TEXT_W * 0.75]), Spacer(1, 6)]
    story.append(F("fig12_anatomy_of_starvation"))
    story.append(F("fig13_simulated_run_stringline"))

    # ---------------- 5 baselines
    story += [PageBreak(), P("5  Baselines (P3)", "h1")]
    story.append(P(
        "Six baselines share one Gymnasium environment (82 discrete actions; the mask is exactly the guard-feasible "
        "trains plus end-epoch): FCFS with three tie-breaks (D7), most-delayed-first (MDF), the tabular "
        "Q-learning RL agent (Khadilkar, 2018), and a delay-only MaskablePPO with a frozen budget (1M steps per seed, 3 seeds) that is "
        "reused unchanged in P5, P5b and P6. All 10 policies ran on all 100 scenarios with 0 deadlocks and 0 checker "
        "failures. PPO training was unstable: every seed peaked near 600k steps and then collapsed, and the 600k "
        f"checkpoints were selected ({F.ref('fig14_training_curves')})."))
    story.append(F("fig14_training_curves"))
    story.append(F("fig15_baselines_test"))

    # ---------------- 6 RQ1
    story += [PageBreak(), P("6  Is there unfairness? Pre-registered bias analysis (P4, RQ1)", "h1")]
    story.append(P(
        "The analysis was pre-registered before any effect was estimated (<font face='DVM'>docs/preregistration.md"
        "</font>). Per scenario, an OLS model regresses d<sub>i</sub> on direction, trip length and entry time; "
        "effects are averaged over the 40 test scenarios with scenario-bootstrap CIs (B = 20,000), Bonferroni over 24 "
        "tests. An effect criterion is met if the adjusted CI excludes 0 and the estimate reaches the practical size "
        "Δ = 30 s/section; the tail criterion requires a worst-decile share A ≥ 0.25 spent in denied "
        "starvation spells. G0 passes if any eligible baseline meets any criterion."))
    story.append(F("fig16_g0_forest"))
    story.append(callout("Gate G0: PASS" + (" (not fragile)" if g0.get("g0_pass") else ""),
                         "Every baseline meets at least the length and tail criteria, and no study sensitivity "
                         f"analysis reverses the verdict ({F.ref('fig17_g0_sensitivity')}). The owner approved "
                         "proceeding to P5, adding FCFS and MDF as comparators and reporting absolute delay.", "pass"))
    story.append(F("fig17_g0_sensitivity"))
    story.append(P(
        "<b>What the pass does and does not show.</b> About 94% of heuristic waiting is physical contention or "
        "deadlock avoidance, and a starved train sees only about 1.4 denials "
        f"({F.ref('fig18_waiting_attribution')}). Delay is concentrated in a tail, but FCFS, MDF and Q-learning RL are "
        f"almost indistinguishable ({F.ref('fig19_delay_concentration')}), and the length effect is mostly a "
        f"per-section normalisation effect ({F.ref('fig20_length_effect')})."))
    story.append(F("fig18_waiting_attribution"))
    story.append(F("fig19_delay_concentration"))
    story.append(F("fig20_length_effect"))

    # ---------------- 7 RQ2
    story += [PageBreak(), P("7  Can it be reduced? Fairness mechanisms (P5, RQ2)", "h1")]
    story.append(P(
        "Two mechanisms were built. <b>R7</b> is a work-conserving heuristic that moves the most urgent feasible "
        "train, with urgency a weighted sum of waiting so far, consecutive denials and time since the last move; with "
        "zero weights it is FCFS trace for trace. <b>R8</b> is MaskablePPO with fairness features and a reward that "
        "adds a starvation penalty, weighted by λ, to normalised delay. The protocol "
        "(<font face='DVM'>docs/p5_protocol.md</font>) was committed before any selection: RQ2 is supported only if a "
        "configuration lowers starvation by ≥ 20% against delay-only PPO <i>and</i> against FCFS at bounded "
        "delay cost."))
    story.append(F("fig21_e3_heuristic_sweep"))
    story.append(F("fig22_r8_sweep_and_ablations"))
    story.append(F("fig23_pareto_test"))
    story.append(F("fig24_g1_comparisons"))
    story.append(callout("Gate G1: RQ2 partly supported by the pre-registered rule; not supported in substance",
                         "Only R7 at τ = 30 meets the target, and only against delay-only PPO. Against FCFS it "
                         "changes nothing: the heuristic only reorders trains that are already feasible, and a starving "
                         "train is usually not feasible. The fairness RL starves more trains than FCFS and MDF at "
                         "1.4-3.8x their delay, and is unstable.", "partly"))

    # ---------------- 8 P5b / post-hoc
    story += [CondPageBreak(80 * mm), P("8  RL v2 and the post-hoc analysis (P5b)", "h1")]
    story.append(P(
        "At the owner's request a bounded, pre-registered follow-up tried to make the fairness RL usable: a liveness "
        "mask (end-epoch masked after 600 s without movement while a train is feasible) and a warm start by "
        "behaviour cloning of FCFS on 53,320 training states (90% imitation accuracy), applied identically to a new "
        "delay-only PPO v2."))
    story.append(F("fig25_warmstart_finetuning"))
    story.append(F("fig26_p5b_test"))
    story.append(callout("P5b addendum: not supported",
                         "The fixes made RL a usable dispatcher (0.99x FCFS delay, every run complete), but all of the "
                         "gain came from imitating FCFS. For every model the best validation checkpoint was the warm "
                         "start itself, and v2-fair starved 6.4% more trains than FCFS (p &lt; 0.001).", "not"))
    story.append(P(
        "The owner then asked that any improvement should count. Because changing the target after seeing test "
        "results cannot be told apart from searching for a result, this was run as a labelled exploratory analysis "
        f"over 336 paired comparisons with Holm correction ({F.ref('fig27_posthoc_any_improvement')}). It does not "
        "replace the verdicts."))
    story.append(F("fig27_posthoc_any_improvement"))

    # ---------------- 9 RQ3
    story += [PageBreak(), P("9  Does bad data make it worse? Observation faults (P6, RQ3)", "h1")]
    lat = s6.loc["fcfs|naive|lat120"]; orc = s6.loc["fcfs|oracle|none"]
    story.append(P(
        "In P6 the dispatcher learns about movements only from messages (one per movement plus a position report "
        "every 300 s, no command acknowledgements). Trains always move correctly and the guard checks every move on "
        "the true state; only the dispatcher's information is degraded. One factor at a time, messages are delayed "
        "(30 s, 120 s), lost (5%, 10%), reordered (10%, 20%) or duplicated (10%). The dispatcher sees them through a "
        "naive view or through the R10 estimator (sequence numbers, dead reckoning, report repair). The frozen "
        "policies FCFS, R7 and RL v2 were run, plus a new age-aware RL: 56 arms and 4,160 test runs in a single "
        "logged evaluation."))
    story.append(F("fig28_e5_dose_response"))
    story.append(F("fig29_g2_primary"))
    story.append(P(
        f"Under 120 s latency, FCFS total delay rises by {pct(lat.total_delay_s / orc.total_delay_s - 1, 0)} "
        f"while the Gini of delay falls by {pct(1 - lat.gini_d / orc.gini_d, 0)} and starvation rises by only "
        f"{pct(lat.starved_1200 / orc.starved_1200 - 1, 1)} ({F.ref('fig30_delay_vs_inequality')}). A stale view "
        "mostly slows the whole line: the dispatcher commands trains that have already moved and misses trains that "
        "have become free, so every train loses time."))
    story.append(F("fig30_delay_vs_inequality"))
    story.append(F("fig31_p6_mitigation"))
    story.append(F("fig32_fault_channel"))
    story.append(callout("Gate G2: RQ3 partly supported",
                         "Late, lost and reordered messages raise starvation significantly but only slightly (+3% to "
                         "+8%); no fault type reaches the pre-registered 10% harm size for two of the three policies. "
                         "Faults mostly make everyone later. The estimator removes duplicate effects and reduces "
                         "reordering errors; the age-aware RL did not help.", "partly"))

    # ---------------- 10 P7
    story += [PageBreak(), P("10  Streaming pipeline and results UI (P7)", "h1")]
    wc = e6["wall_clock"]
    story.append(P(
        "P7 adds no research claim. A Kafka pipeline (R11) carries the P6 information model through two topics and a "
        "separate fault-stage process; commands are not streamed, so every streamed run can be compared one-to-one "
        f"with its in-process run ({F.ref('fig33_streaming_pipeline')}). E6 used validation scenarios only; no test "
        "scenario was touched. A read-only Streamlit UI (R12) shows the stored results, including an animated "
        "corridor replay and a live broker panel."))
    story.append(F("fig33_streaming_pipeline"))
    story.append(F("fig34_e6_checks"))
    story.append(F("fig35_e6_latency_throughput"))
    story.append(callout("E6 passes" if e6.get("pass") else "E6 fails",
                         f"Streamed traces equal the in-process traces at every fault level "
                         f"({e6['zero_fault_streamed_equals_inprocess']}/{e6['zero_fault_runs']} zero-fault, "
                         f"{e6['faulted_streamed_equals_inprocess']}/{e6['faulted_runs']} faulted, "
                         f"{e6['closed_loop_replay_identical']}/{e6['runs']} replays). Median wall clock "
                         f"{wc['inprocess_s_per_run_median']:.1f} s in-process against "
                         f"{wc['stream_s_per_run_median']:.1f} s streamed.", "pass" if e6.get("pass") else "not"))

    # ---------------- 11 conclusions
    story += [CondPageBreak(90 * mm), P("11  Conclusions", "h1")]
    ans = [["", "Pre-registered verdict", "What it means in substance"],
           ["RQ1", "G0 pass", "Equal-priority trains are treated differently in d<sub>i</sub> by trip length, and long "
                              "waits concentrate in a tail, under every baseline. But the effect is shared by "
                              "length-blind FCFS, is mostly a per-section normalisation effect, and sits on waiting "
                              "that is about 94% physical."],
           ["RQ2", "Partly (G1); not (P5b)", "A waiting-history urgency term does not reduce starvation relative to "
                                             "FCFS. The RL variants were worse than FCFS (P5) or an imperfect copy of "
                                             "it (P5b). Post hoc, nothing beats FCFS on any of 14 metrics."],
           ["RQ3", "Partly (G2)", "Unreliable observations raise starvation a little (+3% to +8%) and delay a lot (up "
                                  "to +52%), while delay inequality falls."]]
    story += [table(ans, [TEXT_W * 0.07, TEXT_W * 0.2, TEXT_W * 0.73]), Spacer(1, 6)]
    story.append(P("<b>What is robust</b>", "h2"))
    story += bullets([
        "Infrastructure dominates: on single-capacity sections most waiting is contention or deadlock avoidance that "
        "no reordering of feasible trains can remove.",
        "FCFS is a strong, stable baseline: nothing tested beats it on starvation, and it completes every run.",
        "RL under the frozen budget is fragile: PPO peaked and collapsed; in P5b and P6 every selected checkpoint was "
        "the warm start.",
        "Safety held: 0 checker violations and 0 deadlocks in every study run; the guard refused every unsafe "
        "proposal, including thousands of stale commands under faults.",
        "Reproducibility: byte-identical replays, and streamed runs equal in-process runs at every fault level."])
    story.append(P("<b>Limits</b>", "h2"))
    story += bullets([
        "One corridor, synthetic disruptions, simulation only; not a signalling system.",
        "Fault values come from the E5 grid, not a measured system; RQ3 depends on the no-acknowledgement model.",
        "RL results are limited by training instability under one frozen PPO budget and by 3 seeds instead of 5.",
        "R7 is work-conserving by specification: it can only reorder feasible trains."])
    story.append(P("<b>What could still change the answers (not run)</b>", "h2"))
    story += bullets([
        "A non-work-conserving heuristic that holds other trains to keep a path open for a starving train.",
        "Adding time-since-ready to the RL observation so the warm start can match FCFS exactly; a KL penalty toward "
        "the warm-start policy so fine-tuning cannot drift.",
        "For RQ3: a better teacher or a larger budget for the age-aware RL, and fault rates measured on a real system."])

    # ---------------- appendix
    story += [PageBreak(), P("Appendix: figure index and reproduction", "h1")]
    story.append(P(
        "Every figure is produced by <font face='DVM'>notebooks/report_figures.ipynb</font>, which only reads stored "
        "files (no simulation or training). Each is saved as a 200 dpi PNG and a vector PDF in "
        "<font face='DVM'>docs/figures/</font>; the PDF versions are intended for the paper. To regenerate the "
        "figures and this report: <font face='DVM'>python experiments/build_figure_report.py --execute</font>."))
    rows = [["#", "File (docs/figures/)", "Title", "Section"]]
    for fid, m in F.items.items():
        rows.append([str(F.num[fid]), f"<font face='DVM' size='6.8'>{fid}</font>", m["title"], m["section"]])
    story.append(table(rows, [TEXT_W * 0.05, TEXT_W * 0.36, TEXT_W * 0.36, TEXT_W * 0.23]))
    missing = [f for f in F.items if f not in F.used]
    if missing:
        raise SystemExit(f"figures in the manifest but not placed in the report: {missing}")


def execute_notebook():
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(nb, NOTEBOOK)
    print("executed", NOTEBOOK.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true", help="re-run the figure notebook first")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.execute:
        execute_notebook()
    F = Figures()
    build([], F)                                   # pass 1: record the order figures appear in
    order = list(dict.fromkeys(F.used))
    F.num = {fid: i + 1 for i, fid in enumerate(order)}
    F.items = {fid: F.items[fid] for fid in order} | F.items
    F.used = []
    story = []
    build(story, F)                                # pass 2: figures numbered by appearance
    doc = Doc(a.out)
    doc.multiBuild(story)
    print(f"wrote {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out} "
          f"({len(F.used)} figures, {doc.page} pages)")


if __name__ == "__main__":
    main()
