"""Visual tokens of the results UI (P7): a dark signal-panel look.

Colour carries meaning only:
* train states in the corridor replay: running (teal), held by the
  dispatcher's choice (signal amber: the decision this study is about), held
  because the line ahead was blocked (steel);
* chart series: a categorical palette validated for the dark surface
  (lightness band, chroma, colour-blind separation, contrast >= 3:1).
Type: Barlow (signage-derived) for text, Barlow Condensed for headings and
figures, tabular numerals throughout.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

PANEL = "#0e1b20"       # page
SURFACE = "#13232a"     # plot area, sidebar
RULE = "#24383f"        # grid, dividers
STEEL = "#4d6870"       # track, muted train paths
TEXT = "#e2ebe7"
MUTED = "#92a8ab"

RUNNING = "#46c2ae"
POLICY_HOLD = "#f2b13c"
BLOCKED = "#8aa0a8"
HIGHLIGHT = "#f4f7f5"

# validated with the dataviz palette checker on SURFACE (dark): all checks pass
SERIES = ["#2fa494", "#d08a2a", "#5b8de3", "#cf6b9b", "#8f9c3a", "#9b7be0"]

FONT = "Barlow, 'Segoe UI', system-ui, sans-serif"
FONT_COND = "'Barlow Condensed', 'Arial Narrow', 'Segoe UI', sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], .stMarkdown, .stCaption,
[data-testid="stWidgetLabel"], input, textarea, select, button {{
  font-family: {FONT};
}}
[data-testid="stAppViewContainer"] {{ font-variant-numeric: tabular-nums; }}
h1, h2, h3, [data-testid="stHeading"] * {{
  font-family: {FONT_COND} !important;
  letter-spacing: -0.005em;
}}
h1 {{ font-weight: 600 !important; font-size: 2.9rem !important; line-height: 1.05 !important; }}
h2 {{ font-weight: 600 !important; font-size: 1.65rem !important; margin-top: 1.4rem !important; }}
h3 {{ font-weight: 500 !important; font-size: 1.25rem !important; color: {MUTED}; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {RULE}; }}
[data-testid="stMetricValue"] {{
  font-family: {FONT_COND}; font-weight: 600; font-variant-numeric: tabular-nums;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED}; max-width: 78ch; }}
.fr-lede {{ font-size: 1.08rem; color: {MUTED}; max-width: 70ch; margin: -0.4rem 0 1.2rem 0; line-height: 1.5; }}
.fr-verdict {{ font-family: {FONT_COND}; font-size: 1.35rem; font-weight: 600; color: {POLICY_HOLD};
  text-transform: uppercase; letter-spacing: 0.02em; margin: 0.1rem 0 0.4rem 0; }}
.fr-key {{ display: flex; flex-wrap: wrap; gap: 1.4rem; margin: 0.2rem 0 0.6rem 0; color: {TEXT}; }}
.fr-key span {{ display: inline-flex; align-items: center; gap: 0.45rem; }}
.fr-key i {{ display: inline-block; width: 0.8rem; height: 0.8rem; }}
.fr-key .run {{ background: {RUNNING}; border-radius: 50%; }}
.fr-key .pol {{ background: {POLICY_HOLD}; transform: rotate(45deg); width: 0.7rem; height: 0.7rem; }}
.fr-key .blk {{ border: 2px solid {BLOCKED}; width: 0.7rem; height: 0.7rem; }}
.fr-pulse {{ display: inline-block; width: 0.6rem; height: 0.6rem; border-radius: 50%; margin-right: 0.4rem;
  background: {RUNNING}; box-shadow: 0 0 0 0 rgba(70,194,174,0.6); animation: frpulse 1.8s infinite; }}
.fr-pulse.off {{ background: {BLOCKED}; animation: none; }}
@keyframes frpulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(70,194,174,0.55); }} 70% {{ box-shadow: 0 0 0 0.6rem rgba(70,194,174,0); }} 100% {{ box-shadow: 0 0 0 0 rgba(70,194,174,0); }} }}
@media (prefers-reduced-motion: reduce) {{ .fr-pulse {{ animation: none; }} }}
</style>
"""

_tpl = go.layout.Template()
_tpl.layout = go.Layout(
    font=dict(family=FONT, color=TEXT, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE, colorway=SERIES,
    xaxis=dict(gridcolor=RULE, linecolor=RULE, zeroline=False, tickcolor=RULE, title_font=dict(color=MUTED),
               automargin=True, title_standoff=12),
    yaxis=dict(gridcolor=RULE, linecolor=RULE, zeroline=False, tickcolor=RULE, title_font=dict(color=MUTED),
               automargin=True, title_standoff=12),
    hoverlabel=dict(bgcolor=PANEL, bordercolor=STEEL, font=dict(family=FONT, color=TEXT)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
    margin=dict(l=16, r=16, t=36, b=16),
)
pio.templates["fairrail"] = _tpl
TEMPLATE = "fairrail"
