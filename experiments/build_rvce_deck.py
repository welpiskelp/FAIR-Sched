"""Build the FAIR-Rail review deck in the RVCE template format.

Usage:  python experiments/build_rvce_deck.py [--template rvce.pptx] [--out docs/FAIR-Rail_RVCE_Presentation.pptx]

Starts from the RVCE template deck: keeps its master, background, cover slide,
agenda, literature-review tables and references, and builds every other slide in
the template's own style (italic blue title, light-blue cards, numbered circles,
blue-header tables). All figures come from docs/figures/ (made by
notebooks/report_figures.ipynb); all numbers from the project reports.
Needs python-pptx (not part of requirements.txt).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"

FONT = "Times New Roman"
TITLE_C = RGBColor(0x00, 0x70, 0xC0)
HEAD_C = RGBColor(0x00, 0x58, 0x93)
BODY_C = RGBColor(0x26, 0x26, 0x26)
CARD_C = RGBColor(0xE8, 0xF1, 0xFA)
EDGE_C = RGBColor(0xB9, 0xD0, 0xE6)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
MUTED = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# --------------------------------------------------------------------------- text
def _run(p, text, size, color=BODY_C, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color
    return r


def _para(tf, first):
    return tf.paragraphs[0] if first else tf.add_paragraph()


def _space(p, after=4):
    p.space_after = Pt(after)


def _bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.17))))
    pPr.set("indent", str(-Emu(Inches(0.17))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•")


def fill_text(tf, items, size=13, head=None, head_size=15, bullets=False, after=4):
    """items: list of str, or (bold_lead, rest) tuples."""
    tf.word_wrap = True
    first = True
    if head:
        p = _para(tf, first)
        first = False
        _space(p, after)
        _run(p, head, head_size, HEAD_C, bold=True)
    for it in items:
        p = _para(tf, first)
        first = False
        _space(p, after)
        if bullets:
            _bullet(p)
        if isinstance(it, tuple):
            _run(p, it[0], size, HEAD_C, bold=True)
            _run(p, it[1], size)
        else:
            _run(p, it, size)


# --------------------------------------------------------------------------- shapes
def _plain(shape):
    shape.shadow.inherit = False
    sp = shape._element.spPr
    eff = sp.find(qn("a:effectLst"))
    if eff is None:
        etree.SubElement(sp, qn("a:effectLst"))


def card(slide, x, y, w, h, head=None, items=(), size=13, head_size=15, bullets=False,
         fill=CARD_C, edge=None, anchor=MSO_ANCHOR.TOP, name=None, after=4):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.05
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if edge is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = edge
        s.line.width = Pt(0.75)
    _plain(s)
    if name:
        s.name = name
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = anchor
    fill_text(tf, list(items), size, head, head_size, bullets, after)
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.LEFT
    return s


def circle(slide, x, y, d, label, color=HEAD_C, size=16):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    _plain(s)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, str(label), size, WHITE, bold=True)
    return s


def arrow(slide, x, y, w=0.19, h=0.2):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = HEAD_C
    s.line.fill.background()
    _plain(s)


def textbox(slide, x, y, w, h, text, size=10, color=MUTED, italic=True, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    _run(p, text, size, color, italic=italic)
    return tb


def stat(slide, x, y, w, h, value, label, vsize=24, lsize=11):
    s = card(slide, x, y, w, h, anchor=MSO_ANCHOR.MIDDLE)
    tf = s.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _space(p, 2)
    _run(p, value, vsize, ORANGE, bold=True)
    q = tf.add_paragraph()
    q.alignment = PP_ALIGN.CENTER
    _run(q, label, lsize)
    return s


def picture(slide, fid, x, y, max_w, max_h, center=True):
    path = FIG / f"{fid}.png"
    w, h = Image.open(path).size
    ar = w / h
    pw, ph = max_w, max_w / ar
    if ph > max_h:
        ph, pw = max_h, max_h * ar
    px = x + (max_w - pw) / 2 if center else x
    py = y + (max_h - ph) / 2 if center else y
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    pic.name = fid
    pic._element.nvPicPr.cNvPr.set("descr", f"{fid}.png (simulation, synthetic)")
    return px, py, pw, ph


def table(slide, x, y, w, col_w, rows, size=10, head_size=11, row_h=0.3, head_h=None):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gs.table
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(w * cw / tot)
    for i in range(nr):
        tbl.rows[i].height = Inches(head_h if (i == 0 and head_h) else row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.035)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = HEAD_C if i == 0 else WHITE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if i == 0 else PP_ALIGN.LEFT
            val = rows[i][j]
            if i == 0:
                _run(p, val, head_size, WHITE, bold=True)
            elif isinstance(val, tuple):
                _run(p, val[0], size, val[1], bold=True)
            else:
                _run(p, val, size)
            tcPr = c._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(side), w="6350", cap="flat", cmpd="sng")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr"), val="B9D0E6")
            # schema order: borders before fill
            fill = tcPr.find(qn("a:solidFill"))
            if fill is not None:
                tcPr.remove(fill)
                tcPr.append(fill)
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")
    return gs


# --------------------------------------------------------------------------- deck plumbing
class Deck:
    def __init__(self, template: Path):
        self.prs = Presentation(str(template))
        self.tpl = list(self.prs.slides)
        base = self.tpl[3]  # a plain content slide of the template
        self.layout = base.slide_layout
        self.bg = base._element.cSld.find(qn("p:bg"))
        rid = self.bg.find(".//" + qn("a:blip")).get(qn("r:embed"))
        self.bg_part = base.part.related_part(rid)
        self.sldnum = next(sp for sp in base.shapes if sp.is_placeholder
                           and sp.placeholder_format.type is not None
                           and "SLIDE_NUMBER" in str(sp.placeholder_format.type))
        self.order: list = []

    def keep(self, idx):
        self.order.append(self.tpl[idx])
        return self.tpl[idx]

    def new(self, title, notes=None):
        s = self.prs.slides.add_slide(self.layout)
        for ph in list(s.placeholders):
            ph._element.getparent().remove(ph._element)
        bg = copy.deepcopy(self.bg)
        rid = s.part.relate_to(self.bg_part, RT.IMAGE)
        bg.find(".//" + qn("a:blip")).set(qn("r:embed"), rid)
        s._element.cSld.insert(0, bg)
        s.shapes._spTree.append(copy.deepcopy(self.sldnum._element))
        tb = s.shapes.add_textbox(Inches(1.6), Inches(0.33), Inches(5.8), Inches(0.42))
        tb.name = "Title"
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _run(p, title, 16, TITLE_C, italic=True)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        self.order.append(s)
        return s

    def save(self, out: Path):
        lst = self.prs.slides._sldIdLst
        by_part = {}
        for el in list(lst):
            by_part[self.prs.part.related_part(el.get(qn("r:id")))] = el
        keep = [by_part[s.part] for s in self.order]
        for el in list(lst):
            lst.remove(el)
            if el not in keep:
                self.prs.part.drop_rel(el.get(qn("r:id")))
        for el in keep:
            lst.append(el)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out))


# --------------------------------------------------------------------------- layouts
def fig_card(d, title, fid, head, items, img_w=6.2, cap=None, size=12, notes=None, bullets=True):
    s = d.new(title, notes)
    ch = 0.35 if cap else 0
    px, py, pw, ph = picture(s, fid, 0.4, 1.0, img_w, 3.95 - ch)
    if cap:
        textbox(s, 0.4, py + ph + 0.06, img_w, 0.3, cap)
    cx = 0.4 + img_w + 0.2
    card(s, cx, 1.0, 9.6 - cx, 3.95, head, items, size=size, head_size=14, bullets=bullets)
    return s


def fig_strip(d, title, fid, text, lead=None, notes=None, strip_h=0.62, size=12):
    s = d.new(title, notes)
    top, bottom = 0.95, 5.0 - strip_h - 0.12
    picture(s, fid, 0.4, top, 9.2, bottom - top)
    c = card(s, 0.4, 5.0 - strip_h, 9.2, strip_h, fill=WHITE, edge=EDGE_C, anchor=MSO_ANCHOR.MIDDLE)
    p = c.text_frame.paragraphs[0]
    if lead:
        _run(p, lead + " ", size, HEAD_C, bold=True)
    _run(p, text, size)
    return s


def numbered_rows(s, rows, x=0.4, y0=1.0, w=5.6, h=0.88, gap=0.11, d=0.45, size=12, head_size=12):
    for k, r in enumerate(rows):
        y = y0 + k * (h + gap)
        circle(s, x, y + (h - d) / 2, d, k + 1, size=14)
        if isinstance(r, tuple):
            card(s, x + d + 0.15, y, w, h, r[0], [r[1]], size=11, head_size=head_size,
                 anchor=MSO_ANCHOR.MIDDLE, after=2)
        else:
            card(s, x + d + 0.15, y, w, h, None, [r], size=size, anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- content
LIT_GAPS = {
    6: ["Minimises total cost; how delay is spread across individual trains is not reported.",
        "Optimises total delay on one HSR line; no per-train fairness or starvation measure.",
        "Value-based RL scored on aggregate delay; whether some trains wait far longer is not examined.",
        "Metro strategies judged on total delay; distribution across trains not analysed."],
    7: ["One model for TTO and TTR with an aggregate objective; no fairness or tail-delay metric.",
        "Prediction-oriented; no dispatching policy whose bias could be tested.",
        "Double-track HSR; single-track crossings and starvation of individual trains not studied.",
        "Planning stage only; no real-time dispatching or per-train delay spread."],
    8: ["Offline optimisation of averages; the tail of the delay distribution is not reported.",
        "Reports total-delay reduction only; equity between trains not considered.",
        "Survey; fairness among trains is not identified as an objective.",
        "Learned rules judged on aggregate delay; no held-out comparison with plain FCFS on equity."],
    9: ["Single objective, true state assumed; no observation faults or pre-registered evaluation.",
        "Basis of our Q-learning RL baseline (P3); objective J only, no starvation metric.",
        "Urban-rail survey; single-track crossings and fairness not covered.",
        "Critical-first order reused in our simulator; its effect on individual trains is unmeasured."],
}


def build(d: Deck):
    # 1-3 cover, title, agenda (template)
    d.keep(0)
    t = d.keep(1)
    for sh in t.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Delay-Aware"):
            runs = sh.text_frame.paragraphs[0].runs
            runs[0].text = "FAIR-Rail: Starvation and Fairness in Single-Track Train Dispatching"
    d.keep(2)

    # 4 problem
    s = d.new("Identification of Problem and Detailed Analysis",
              "Frame the question: total delay hides who pays for it.")
    cards = [
        ("Problem domain", "Dispatching trains on a single-track corridor. Each section holds one train, so opposing "
         "trains must cross at stations, and moving one train always costs another train time."),
        ("Potential for AI and industrial relevance", "Dispatch rules (FCFS, most-delayed-first) and RL dispatchers are "
         "judged on total delay. A policy can look efficient while a few trains wait far longer than the rest."),
        ("Statement of the problem", "Do dispatch policies starve individual equal-priority trains, and can an urgency "
         "heuristic or fairness-aware RL reduce starvation at a bounded cost in delay, also under unreliable observations?"),
        ("Purpose and uniqueness", "A pre-registered simulation study with gates: analysis rules committed to git before any "
         "result, held-out test scenarios used once, null results allowed to stand. Measures starvation, not only delay."),
    ]
    for k, (h, b) in enumerate(cards):
        card(s, 0.4 + (k % 2) * 4.7, 1.0 + (k // 2) * 2.0, 4.5, 1.85, h, [b], size=13)

    # 5 problem analysis: corridor
    s = d.new("Problem Analysis: The Konkan Corridor")
    for k, (v, l) in enumerate([("59", "stations on one line"), ("58", "single-track sections, capacity 1"),
                                ("81", "analysed trains, all priority 1"),
                                ("62.5%", "traversals timetabled faster than the minimum run time")]):
        stat(s, 0.4 + k * 2.33, 1.0, 2.2, 1.0, v, l, vsize=22, lsize=10)
    picture(s, "fig05_corridor_and_scenario_locations", 0.4, 2.15, 5.7, 2.85)
    card(s, 6.3, 2.15, 3.3, 1.35, "Timetable is not feasible",
         ["401 section conflicts in the raw timetable, most head-on. A feasible reference needs an optimiser (CP-SAT)."],
         size=11, head_size=12)
    card(s, 6.3, 3.65, 3.3, 1.35, "Deadlock risk",
         ["Without slot reservation, greedy dispatching deadlocks in 10 of 10 runs; with it, in 0 of 10."],
         size=11, head_size=12)

    # 6-10 literature (template), gaps reframed
    d.keep(5)
    for idx, gaps in LIT_GAPS.items():
        sl = d.keep(idx)
        tbl = next(sh for sh in sl.shapes if sh.has_table).table
        for r, g in enumerate(gaps, start=1):
            runs = tbl.cell(r, 5).text_frame.paragraphs[0].runs
            runs[0].text = g
            for x in runs[1:]:
                x.text = ""

    # 11 research gap
    s = d.new("Research Gap")
    numbered_rows(s, [
        ("Fairness among equal-priority trains", "Studies optimise total or weighted delay; none asks whether "
         "individual trains are starved, left waiting far longer than the rest."),
        ("Single-track corridors", "Most work uses double-track high-speed or metro lines. On single track every "
         "crossing is a conflict, and deadlock avoidance shapes the waiting."),
        ("Evaluation rigour", "RL dispatchers are rarely compared with plain FCFS on held-out scenarios under "
         "criteria fixed before the results were seen."),
        ("Unreliable observations", "Dispatchers are assumed to see the true state; the effect of late, lost or "
         "reordered messages on fairness is unexamined."),
    ], w=5.0, h=0.9, gap=0.1, d=0.5)
    card(s, 6.35, 1.0, 3.25, 3.9, fill=WHITE, edge=EDGE_C)
    picture(s, "fig12_anatomy_of_starvation", 6.45, 1.1, 3.05, 3.0)
    textbox(s, 6.45, 4.25, 3.05, 0.55, "Anatomy of starvation: one train's delay split by hold reason "
            "(simulation, synthetic).", size=10, align=PP_ALIGN.CENTER)

    # 12 objectives
    s = d.new("Objectives")
    numbered_rows(s, [
        "Build a validated, deterministic single-track simulator with a safety guard, deadlock avoidance and an "
        "independent checker for the Konkan corridor.",
        "RQ1: test whether FCFS, MDF and Q-learning RL treat equal-priority trains systematically differently by "
        "direction, trip length or entry time.",
        "RQ2: test whether a waiting-history urgency heuristic (R7) or fairness-aware RL (R8) reduces starvation at a "
        "bounded cost in delay.",
        "RQ3: test whether late, lost, duplicated or reordered observations make unfairness worse, and whether an "
        "estimator mitigates it.",
        "Stream the simulation through Kafka, check that it reproduces in-process runs (E6), and present the results "
        "in a read-only UI.",
    ], x=0.4, y0=0.95, w=8.6, h=0.72, gap=0.1, d=0.45, size=13)

    # 13 methodology
    s = d.new("Methodology")
    steps = [
        ("Data validation (P0)", "Konkan data loaded read-only; structure checks; decisions D1-D3 (exclusions, "
         "MinRunTime rule)."),
        ("Simulator and guard (P1)", "Event-driven, integer-second simulator; guard with slot reservation; "
         "independent checker; E1 tests."),
        ("Definitions and scenarios (P2)", "Frozen metrics (d_i, waiting, starvation); CP-SAT reference; 100 seeded "
         "scenarios split 40/20/40."),
        ("Baselines and bias test (P3-P4)", "FCFS x3, MDF, Q-learning RL, PPO; pre-registered bias analysis, then "
         "gate G0."),
        ("Fairness mechanisms (P5, P5b)", "R7 urgency heuristic and R8 fairness RL; sweeps, ablations, warm start, "
         "then gate G1."),
        ("Faults and streaming (P6-P7)", "Observation faults, estimator, age-aware RL (gate G2); Kafka pipeline and "
         "results UI (E6)."),
    ]
    for k, (h, b) in enumerate(steps):
        x, y = 0.4 + (k % 3) * 3.1, 1.0 + (k // 3) * 2.0
        c = card(s, x, y, 2.95, 1.85, h, [b], size=12, head_size=13)
        c.text_frame.margin_top = Inches(0.25)
        circle(s, x + 0.08, y - 0.14, 0.36, k + 1, color=ORANGE, size=12)

    # 14 roadmap
    fig_card(d, "Methodology: Study Roadmap and Gates", "fig03_study_roadmap", "Rules for every phase", [
        "Every run seeded; a replay gives a byte-identical trace.",
        "Analysis rules committed to git before results.",
        "Test split evaluated once per phase, logged with the protocol hash.",
        "Paired design: all policies on identical scenarios.",
        "At each gate: stop, report, wait for approval.",
    ], img_w=6.3, size=12)

    # 15 architecture
    fig_card(d, "Design: System Architecture", "fig04_system_architecture", "Adherence to SRS", [
        ("Functional: ", "simulate, dispatch, score, stream, display."),
        ("Safety: ", "the guard checks every move against the true state; the checker never imports the simulator."),
        ("Non-functional: ", "deterministic, read-only data, provenance stored per run."),
        ("Extensible: ", "all policies share one Gymnasium environment."),
    ], img_w=6.3, size=12)

    # 16 modules
    s = d.new("Design: Module-Level Functional Description")
    table(s, 0.4, 1.0, 9.2, [1.2, 1.5, 3.4, 3.1], [
        ["Module", "Package", "Functional description", "Key elements"],
        ["Data", "src/data", "Validated loader, itineraries, conflict counter, scenario generator",
         "load_corridor(), build_itineraries(), 40/20/40 splits"],
        ["Simulator", "src/sim", "Event-driven simulator and guard; decision epochs with move(i) / hold(i)",
         "STUDY_SIM_CONFIG, guard reason codes"],
        ["Checker", "src/checker", "Validates a finished trace on its own; never imports the simulator",
         "Section exclusivity, station capacity, minimum times"],
        ["Reference", "src/reference", "CP-SAT conflict-free reference schedule (never a policy)",
         "Objective 239,270 min, gap 52.6%"],
        ["Baselines", "src/baselines, src/envs", "FCFS x3, MDF, Q-learning RL, MaskablePPO; RailDispatchEnv",
         "82 actions; mask = guard-feasible trains"],
        ["Fairness", "src/fairness", "Metrics, bias statistics, R7 heuristic, R8 fairness RL",
         "Gini, starvation, bootstrap CIs, Holm"],
        ["Faults", "src/faults", "Fault channel, belief views, estimator, privileged teacher",
         "Latency, loss, reordering, duplicates"],
        ["Streaming, UI", "src/streaming, ui/", "Kafka pipeline; read-only Streamlit results UI",
         "fairrail.line.v1, fairrail.observed.v1"],
    ], size=10, row_h=0.42)

    # 17 flow
    s = d.new("Implementation: Flow of a Simulated Run")
    flow = ["Load scenario: releases, initial delays, closures", "Advance clock to the next event (integer s)",
            "Collect the trains ready at this epoch", "Guard marks each ready train feasible or not",
            "Policy picks a train: FCFS, MDF, R7 or RL", "move(i) checked by the guard, or hold(i) for 60 s",
            "Repeat until no feasible move; end epoch", "Gridlock check keeps every train able to finish",
            "Trace written; checker validates it alone", "Metrics: d_i, waiting by class, starvation, Gini"]
    for k, txt in enumerate(flow):
        col, row = k % 5, k // 5
        x, y = 0.4 + col * 1.87, 1.05 + row * 1.75
        card(s, x, y, 1.62, 1.35, None, [txt], size=11, anchor=MSO_ANCHOR.MIDDLE)
        circle(s, x + 0.05, y - 0.12, 0.32, k + 1, color=ORANGE, size=11)
        if col < 4:
            arrow(s, x + 1.65, y + 0.58)
    c = card(s, 0.4, 4.35, 9.2, 0.6, fill=WHITE, edge=EDGE_C, anchor=MSO_ANCHOR.MIDDLE)
    _run(c.text_frame.paragraphs[0], "Steps 2-7 repeat until every train has finished or the horizon is reached. "
         "Unfinished trains keep their accrued delay plus 2 h (D8).", 12)

    # 18 metrics
    s = d.new("Implementation: Metrics and Definitions")
    card(s, 0.4, 1.0, 4.3, 3.95, None, [
        ("Free-flow time F_i: ", "minimum halts plus minimum run times, the train alone on the line."),
        ("Delay D_i: ", "travel time minus F_i, measured from the release time."),
        ("Normalised delay d_i = D_i / n_i ", "in s/section (n_i = route length). All fairness metrics use d_i."),
        ("Starvation: ", "a waiting spell longer than τ (τ = 20 min; also 10 and 30)."),
        ("Run metrics: ", "total delay, Gini of d_i, worst-decile mean, share starved, completion."),
    ], size=12, bullets=True, after=6)
    textbox(s, 4.9, 1.0, 4.7, 0.3, "Every hold is classed by the guard's reason code", size=12, color=HEAD_C,
            italic=False)
    table(s, 4.9, 1.35, 4.7, [1.1, 1.9, 1.9], [
        ["Hold class", "Guard reasons", "Meaning"],
        ["policy", "policy_hold", "Feasible, but the policy held it"],
        ["physical", "section_occupied, station_full, headway", "Resource contention"],
        ["reservation", "reserved_slot, no_slot_beyond, gridlock", "Deadlock avoidance (D4)"],
        ["disruption", "closed, active restriction", "Caused by the scenario; not in W_i"],
    ], size=10, row_h=0.6)

    # 19 deadlock avoidance
    fig_strip(d, "Implementation: Deadlock Avoidance", "fig09_deadlock_avoidance",
              "Without slot reservation, greedy dispatching deadlocks in 10/10 Konkan runs; with it, 0/10. Adding the "
              "gridlock check (D4 revised) cut scenario deadlocks from 13-14/100 to 0/100.", lead="E1 passes.")

    # 20 scenarios
    fig_strip(d, "Implementation: Scenarios and Splits", "fig11_scenario_parameters",
              "Each scenario applies all four disruptions: denser releases, initial delays (Exp 15 min, cap 90), one "
              "station track lost for 60-240 min, one section closed for 30-120 min. Held out by location and seed: "
              "40 train / 20 validation / 40 test.", lead="100 seeded scenarios.", strip_h=0.8, size=11)

    # 21 results overview
    s = d.new("Experimental Results and Analysis")
    card(s, 0.4, 1.0, 2.95, 3.95, "Evaluation metrics", [
        "Total delay per scenario (h)", "Share of trains starved at τ = 10 / 20 / 30 min",
        "Gini of d_i, worst-decile mean", "Train completion", "Checker violations and deadlocks"],
        size=12, bullets=True)
    card(s, 3.5, 1.0, 2.95, 3.95, "Experimental dataset", [
        "Konkan: 59 stations, 58 sections, 81 trains", "100 seeded scenarios; 40 held-out test scenarios",
        "1,000 baseline runs, 1,580 sweep runs, 960 P5/P5b test runs, 4,160 fault runs"],
        size=12, bullets=True)
    card(s, 6.6, 1.0, 3.0, 3.95, "Performance analysis (summary)", [
        "FCFS: 127.9 h delay, 51.3% starved at 20 min", "Nothing beats FCFS on starvation",
        "Fairness RL: +24% starvation vs FCFS", "120 s latency: delay +52%, Gini of d_i −23%",
        "0 checker violations, 0 deadlocks"], size=12, bullets=True)

    # 22 headline
    fig_card(d, "Results: Headline", "fig02_headline", "Reading the chart", [
        "All dispatchers on 40 held-out test scenarios, τ = 20 min, 95% CIs.",
        "Down-left is better.",
        "FCFS, MDF, Q-learning RL and the R7 heuristic cluster together.",
        "Every RL variant is either slower and more starving (PPO, R8) or an imperfect copy of FCFS (RL v2).",
    ], img_w=5.5, size=12)

    # 23 baselines
    fig_strip(d, "Results: Baselines on the Test Split (P3)", "fig15_baselines_test",
              "FCFS, MDF and Q-learning RL complete every run at about 125-128 h. Delay-only PPO is unstable: it peaks "
              "near 600k steps, then collapses, ending at 458 h and 95.7% completion.", lead="Baselines.")

    # 24-25 RQ1
    fig_card(d, "RQ1: Pre-Registered Bias Effects (Gate G0)", "fig16_g0_forest", "G0 passes", [
        "Every baseline meets the length and tail criteria; no sensitivity analysis reverses it.",
        "Length effect is mostly a per-section normalisation effect.",
        "FCFS tie-breaks: no pairwise difference after correction.",
    ], img_w=6.3, size=12, cap="Effects on d_i with 95% and Bonferroni intervals; dashed lines at ±30 s/section.")
    fig_strip(d, "RQ1: Why Trains Wait", "fig18_waiting_attribution",
              "About 94% of heuristic waiting is physical contention or deadlock avoidance, which no reordering of "
              "feasible trains can remove. Starved trains see only about 1.4 denials each.",
              lead="Infrastructure dominates.")

    # 26-28 RQ2
    fig_card(d, "RQ2: Starvation Against Delay (Test Split)", "fig23_pareto_test", "Gate G1", [
        "R7 sits on top of FCFS at each threshold.",
        "R8 fairness RL lies far to the right and higher: 1.4-3.8x the delay.",
        "Only R7 at τ = 30 meets the target, and only against delay-only PPO.",
        "Verdict: partly supported by rule; not supported in substance.",
    ], img_w=6.3, size=12)
    fig_strip(d, "RQ2: G1 Paired Comparisons", "fig24_g1_comparisons",
              "Against FCFS, no configuration lowers starvation; R8 raises it by 24% (τ = 20) and 36% (τ = 30). "
              "R7 only reorders trains that are already feasible.", lead="Nothing beats FCFS.")
    fig_strip(d, "RQ2: P5b Warm Start and Fine-Tuning", "fig25_warmstart_finetuning",
              "Liveness mask and FCFS warm start bring RL to 0.99x FCFS delay, but for all 8 models the best "
              "checkpoint was the warm start: PPO fine-tuning never improved on it.", lead="P5b: not supported.")

    # 29-30 RQ3
    fig_card(d, "RQ3: Fault Dose-Response (E5)", "fig28_e5_dose_response", "Gate G2: partly supported", [
        "Latency, loss and reordering raise starvation significantly but slightly (+3% to +8%).",
        "No fault type reaches the +10% harm size.",
        "The estimator removes duplicate effects and halves reordering error.",
        "Age-aware RL did not help.",
    ], img_w=5.8, size=12)
    fig_strip(d, "RQ3: Faults Raise Delay More Than Unfairness", "fig30_delay_vs_inequality",
              "A stale view slows the whole line: at 120 s latency total delay rises 52% while the Gini of delay falls "
              "23%. Every train loses time, so inequality drops.", lead="Everyone is later.")

    # 31-32 P7
    fig_strip(d, "P7: Kafka Streaming Pipeline", "fig33_streaming_pipeline",
              "Simulator events go through Kafka topics and a separate fault stage to the dispatcher's view. Commands "
              "act on the simulator directly, checked by the true guard, so streamed runs compare one-to-one with P6.",
              lead="Design (R11).", strip_h=0.8, size=11)
    s = d.new("P7: E6 Streamed Runs Reproduce In-Process Runs")
    table(s, 0.4, 1.0, 5.6, [3.9, 1.7], [
        ["E6 check", "Result"],
        ["Zero-fault streamed trace = in-process trace", ("80 of 80", HEAD_C)],
        ["Zero-fault streamed trace = oracle run", ("60 of 60", HEAD_C)],
        ["Faulted streamed trace = P6 session", ("55 of 55", HEAD_C)],
        ["Channel and session counters equal", ("135 of 135", HEAD_C)],
        ["Stage / closed-loop replay identical", ("135 of 135", HEAD_C)],
        ["Load test, 1-4 concurrent runs", ("7 of 7", HEAD_C)],
        ["Burst replay (batches of 100, 1,000)", ("2 of 2", HEAD_C)],
    ], size=11, row_h=0.49)
    stat(s, 6.2, 1.0, 3.4, 1.2, "2.5 ms", "median round trip per watermark")
    stat(s, 6.2, 2.37, 3.4, 1.2, "6,083/s", "records at 4 concurrent runs")
    stat(s, 6.2, 3.74, 3.4, 1.2, "11x", "slower than in-process (25.7 s vs 2.4 s per run)")

    # 33 findings
    fig_strip(d, "Findings at a Glance", "fig01_findings_overview",
              "Waiting is mostly physical; no fairness mechanism beats FCFS on starvation; a stale view raises delay "
              "far more than starvation.", lead="Three findings.")

    # 34 verdicts
    s = d.new("Verdicts on the Research Questions")
    table(s, 0.4, 1.0, 9.2, [3.0, 0.9, 1.9, 3.4], [
        ["Question", "Gate", "Verdict", "In one sentence"],
        ["RQ1. Do FCFS, MDF and Q-learning RL treat equal-priority trains differently?", "G0",
         ("Pass (not fragile)", RGBColor(0x0A, 0x7A, 0x1E)),
         "Length effect and a concentrated delay tail under every baseline; ~94% of waiting is physical."],
        ["RQ2. Does an urgency term reduce starvation at a bounded delay cost?", "G1 + P5b",
         ("Partly by rule; not in substance", ORANGE),
         "R7 behaves like FCFS; fairness RL starves more; nothing beats FCFS."],
        ["RQ3. Do unreliable observations make unfairness worse?", "G2", ("Partly supported", ORANGE),
         "Starvation +3% to +8%, none at the 10% harm size; delay +52% at 120 s latency."],
        ["E6. Does a Kafka-streamed run reproduce the in-process run?", "P7", ("Passes", RGBColor(0x0A, 0x7A, 0x1E)),
         "80/80, 55/55 and 135/135 identical replays."],
    ], size=11, row_h=0.8, head_h=0.4)

    # 35 conclusion
    s = d.new("Conclusion")
    numbered_rows(s, [
        "On this corridor, unfairness among equal-priority trains is driven mainly by the single-track "
        "infrastructure, not by the dispatch rule.",
        "Plain FCFS could not be beaten on starvation by an urgency heuristic or by reinforcement learning.",
        "With the fixed PPO budget, RL never improved on a warm start that copied FCFS.",
        "Unreliable observations slow the whole line far more than they deepen starvation.",
    ], size=12)
    stat(s, 6.9, 1.0, 2.7, 1.85, "94%", "of heuristic waiting is physical contention or deadlock avoidance",
         vsize=30, lsize=12)
    stat(s, 6.9, 3.0, 2.7, 1.85, "0", "checker violations and deadlocks in every study run", vsize=30, lsize=12)

    # 36 future work
    s = d.new("Future Work")
    fw = [("Non-work-conserving heuristic", "Hold other trains to keep a path open for a starving train."),
          ("Richer RL observation", "Add time since ready, so the warm start can match FCFS exactly."),
          ("Stable fine-tuning", "Smaller PPO steps or a KL penalty towards the warm-start policy."),
          ("Better fault-aware RL", "A stronger teacher or a larger budget for the age-aware RL."),
          ("Real data", "Fault rates measured from a real system; more corridors and real disruptions."),
          ("Publication", "Write up the pre-registered study and its null results as a paper.")]
    for k, (h, b) in enumerate(fw):
        card(s, 0.4 + (k % 3) * 3.1, 1.0 + (k // 3) * 2.0, 2.95, 1.85, h, [b], size=13, head_size=14)

    # 37 demo
    s = d.new("Demonstration of the Project")
    picture(s, "fig13_simulated_run_stringline", 0.4, 1.0, 6.0, 3.55)
    textbox(s, 0.4, 4.62, 6.0, 0.35, "A simulated FCFS run: waits over 20 min marked (simulation, synthetic).",
            align=PP_ALIGN.CENTER)
    card(s, 6.65, 1.0, 2.95, 3.95, "What the demo shows", [
        "Corridor replay: animated run and time-station diagram",
        "Run browser over stored P3-P7 runs",
        "Delay, waiting and fairness views with CIs",
        "Streaming panel: E6 checks and live broker offsets",
        "streamlit run ui/app.py",
    ], size=12, head_size=14, bullets=True)

    # 38 paper
    s = d.new("Paper Publication")
    rows = [("Working title", "FAIR-Rail: Do Dispatch Policies Starve Trains on a Single-Track Corridor? "
             "A Pre-registered Simulation Study"),
            ("Authors", "Aarush Jaiswal, Shreya Ravi"),
            ("Key contribution", "Gated, pre-registered test of dispatch fairness: FCFS is not beaten on starvation; "
             "waiting is mostly physical"),
            ("Target venue", "[Add journal / conference name]"),
            ("Status", "[Add status: draft / submitted / accepted]")]
    for k, (h, b) in enumerate(rows):
        y = 1.0 + k * 0.78
        c = card(s, 0.4, y, 2.0, 0.65, fill=HEAD_C, anchor=MSO_ANCHOR.MIDDLE)
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _run(p, h, 13, WHITE, bold=True)
        card(s, 2.55, y, 7.05, 0.65, None, [b], size=12, anchor=MSO_ANCHOR.MIDDLE)

    # 39 references (template)
    d.keep(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(ROOT / "rvce.pptx"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "FAIR-Rail_RVCE_Presentation.pptx"))
    a = ap.parse_args()
    d = Deck(Path(a.template))
    build(d)
    d.save(Path(a.out))
    print(f"wrote {a.out} ({len(d.order)} slides)")


if __name__ == "__main__":
    main()
