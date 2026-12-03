r"""Generate the FloodRoute AI academic presentation (PPTX).

Run with:
    .\venv\Scripts\python.exe src\generate_presentation.py

Professional, information-dense layout: section dividers, two-column
text+figure slides, KPI cards, styled tables and full-bleed maps.
Uses the real project maps, charts, and model results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MAPS = ROOT / "outputs" / "maps"
GRAPHS = ROOT / "outputs" / "graphs"
OUT = REPORTS / "FloodRoute_AI_Presentation.pptx"

# ---- Palette ----
NAVY = RGBColor(0x0B, 0x3D, 0x5C)
NAVY_DK = RGBColor(0x07, 0x2A, 0x40)
TEAL = RGBColor(0x1F, 0x7A, 0x8C)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)
GREY = RGBColor(0x33, 0x41, 0x4D)
GREY_LT = RGBColor(0x6B, 0x7A, 0x87)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
PALE_TEAL = RGBColor(0xE6, 0xF2, 0xF4)
PALE_PURPLE = RGBColor(0xEF, 0xE9, 0xFD)
GOLD = RGBColor(0xF2, 0xB1, 0x2E)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = prs.slide_width
SH = prs.slide_height

_page = {"n": 0}


# ------------------------------------------------------------------ helpers
def _bg(slide, color=LIGHT):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _rect(slide, left, top, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    sp = slide.shapes.add_shape(shape, left, top, w, h)
    sp.fill.solid()
    sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(1)
    sp.shadow.inherit = False
    return sp


def _footer(slide, dark=False):
    _page["n"] += 1
    color = RGBColor(0xBF, 0xD7, 0xE6) if dark else GREY_LT
    box = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(9), Inches(0.35))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = "FloodRoute AI  |  Karachi Urban Flood Risk & Emergency Routing"
    p.font.size = Pt(10)
    p.font.color.rgb = color
    num = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.35))
    ntf = num.text_frame
    np_ = ntf.paragraphs[0]
    np_.text = str(_page["n"])
    np_.alignment = PP_ALIGN.RIGHT
    np_.font.size = Pt(10)
    np_.font.color.rgb = color


def _title_bar(slide, title, kicker=None):
    _rect(slide, 0, 0, SW, Inches(1.15), NAVY)
    _rect(slide, 0, Inches(1.15), SW, Inches(0.07), PURPLE)
    _rect(slide, 0, Inches(1.15), Inches(2.2), Inches(0.07), GOLD)
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(11.5), Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(27)
    p.font.bold = True
    p.font.color.rgb = WHITE
    if kicker:
        kb = slide.shapes.add_textbox(Inches(0.57), Inches(0.82), Inches(11), Inches(0.3))
        kp = kb.text_frame.paragraphs[0]
        kp.text = kicker.upper()
        kp.font.size = Pt(11)
        kp.font.bold = True
        kp.font.color.rgb = RGBColor(0xBF, 0xD7, 0xE6)


def _fit(path, max_w, max_h):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = ih / iw
    width = max_w
    height = width * ratio
    if height > max_h:
        height = max_h
        width = height / ratio
    return int(width), int(height)


def _bullets(slide, left, top, width, height, items, size=17, color=GREY,
             bullet_color=PURPLE, spacing=8):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "\u25AA  " + item if not item.startswith(" ") else item
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(spacing)
        p.line_spacing = 1.05
        # color the bullet glyph via first run
        if p.runs:
            p.runs[0].font.color.rgb = bullet_color
            p.runs[0].font.bold = True
    return box


def _card(slide, left, top, w, h, fill=CARD, line=RGBColor(0xE2, 0xE8, 0xEF)):
    return _rect(slide, left, top, w, h, fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE)


def _kpi(slide, left, top, w, h, number, label, accent=TEAL, sub=None):
    _card(slide, left, top, w, h)
    _rect(slide, left, top, Inches(0.12), h, accent, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    nb = slide.shapes.add_textbox(left + Inches(0.3), top + Inches(0.18), w - Inches(0.4), Inches(0.9))
    np_ = nb.text_frame.paragraphs[0]
    np_.text = number
    np_.font.size = Pt(34)
    np_.font.bold = True
    np_.font.color.rgb = accent
    lb = slide.shapes.add_textbox(left + Inches(0.3), top + Inches(1.05), w - Inches(0.4), Inches(0.9))
    ltf = lb.text_frame
    ltf.word_wrap = True
    lp = ltf.paragraphs[0]
    lp.text = label
    lp.font.size = Pt(13)
    lp.font.color.rgb = GREY
    if sub:
        sp = ltf.add_paragraph()
        sp.text = sub
        sp.font.size = Pt(10)
        sp.font.color.rgb = GREY_LT


# ------------------------------------------------------------------ layouts
def title_slide(title, subtitle, meta):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide, NAVY)
    # decorative bands
    _rect(slide, 0, Inches(4.35), SW, Inches(0.09), PURPLE)
    _rect(slide, 0, Inches(4.44), Inches(4.5), Inches(0.09), GOLD)
    _rect(slide, 0, 0, Inches(0.35), SH, TEAL)
    box = slide.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(11.6), Inches(2.4))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE
    box2 = slide.shapes.add_textbox(Inches(0.9), Inches(4.75), Inches(11.6), Inches(1.3))
    tf2 = box2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xBF, 0xD7, 0xE6)
    box3 = slide.shapes.add_textbox(Inches(0.9), Inches(6.3), Inches(11.6), Inches(0.6))
    p3 = box3.text_frame.paragraphs[0]
    p3.text = meta
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(0x8F, 0xB4, 0xC9)


def section_slide(number, title, subtitle):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide, NAVY)
    _rect(slide, 0, 0, Inches(0.35), SH, PURPLE)
    num = slide.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(4), Inches(2))
    np_ = num.text_frame.paragraphs[0]
    np_.text = number
    np_.font.size = Pt(120)
    np_.font.bold = True
    np_.font.color.rgb = TEAL
    box = slide.shapes.add_textbox(Inches(0.9), Inches(3.7), Inches(11), Inches(1.4))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE
    box2 = slide.shapes.add_textbox(Inches(0.9), Inches(5.1), Inches(11), Inches(1.2))
    tf2 = box2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.size = Pt(17)
    p2.font.color.rgb = RGBColor(0xBF, 0xD7, 0xE6)


def two_col_slide(title, bullets, image, caption=None, kicker=None, size=17,
                  accent=PURPLE, img_side="right"):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide)
    _title_bar(slide, title, kicker)
    top = Inches(1.6)
    h = Inches(5.2)
    if img_side == "right":
        text_left, text_w = Inches(0.6), Inches(5.5)
        img_left, img_w = Inches(6.4), Inches(6.3)
    else:
        img_left, img_w = Inches(0.6), Inches(6.3)
        text_left, text_w = Inches(7.2), Inches(5.5)
    _bullets(slide, text_left, top, text_w, h, bullets, size=size, bullet_color=accent)
    path = Path(image)
    if path.exists():
        w, hh = _fit(path, img_w, Inches(4.7))
        left = img_left + int((img_w - w) / 2)
        # soft card behind image
        _card(slide, img_left, top, img_w, Inches(4.9), fill=WHITE)
        slide.shapes.add_picture(str(path), left, top + Inches(0.1), width=w, height=hh)
        if caption:
            cb = slide.shapes.add_textbox(img_left, top + Inches(5.0), img_w, Inches(0.4))
            cp = cb.text_frame.paragraphs[0]
            cp.text = caption
            cp.alignment = PP_ALIGN.CENTER
            cp.font.size = Pt(11)
            cp.font.italic = True
            cp.font.color.rgb = GREY_LT
    _footer(slide)
    return slide


def image_slide(title, image, caption=None, insights=None, kicker=None):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide)
    _title_bar(slide, title, kicker)
    path = Path(image)
    top = Inches(1.55)
    img_w = Inches(8.5) if insights else Inches(11.6)
    if path.exists():
        w, hh = _fit(path, img_w, Inches(5.2))
        left = Inches(0.55) + int((img_w - w) / 2)
        slide.shapes.add_picture(str(path), left, top, width=w, height=hh)
    if insights:
        px = Inches(9.3)
        _card(slide, px, top, Inches(3.5), Inches(5.2), fill=NAVY, line=None)
        ib = slide.shapes.add_textbox(px + Inches(0.3), top + Inches(0.3), Inches(2.9), Inches(4.6))
        tf = ib.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "KEY INSIGHTS"
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = GOLD
        for it in insights:
            pp = tf.add_paragraph()
            pp.text = "\u25AA  " + it
            pp.font.size = Pt(13)
            pp.font.color.rgb = WHITE
            pp.space_before = Pt(10)
            pp.line_spacing = 1.05
    if caption:
        cb = slide.shapes.add_textbox(Inches(0.55), Inches(6.85), Inches(8.5), Inches(0.4))
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.font.size = Pt(11)
        cp.font.italic = True
        cp.font.color.rgb = GREY_LT
    _footer(slide)
    return slide


def kpi_slide(title, cards, bullets=None, kicker=None):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide)
    _title_bar(slide, title, kicker)
    n = len(cards)
    gap = Inches(0.3)
    total_w = Inches(12.2)
    cw = int((total_w - gap * (n - 1)) / n)
    left0 = Inches(0.55)
    top = Inches(1.8)
    accents = [TEAL, PURPLE, GOLD, NAVY, TEAL]
    for i, (num, label, sub) in enumerate(cards):
        _kpi(slide, left0 + i * (cw + gap), top, cw, Inches(2.2),
             num, label, accent=accents[i % len(accents)], sub=sub)
    if bullets:
        _bullets(slide, Inches(0.7), Inches(4.4), Inches(12), Inches(2.4),
                 bullets, size=16)
    _footer(slide)
    return slide


def table_slide(title, headers, rows, caption=None, highlight_last=False, kicker=None):
    slide = prs.slides.add_slide(BLANK)
    _bg(slide)
    _title_bar(slide, title, kicker)
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl = slide.shapes.add_table(n_rows, n_cols, Inches(0.6), Inches(1.65),
                                 Inches(12.1), Inches(0.5 * n_rows)).table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        para = cell.text_frame.paragraphs[0]
        para.font.color.rgb = WHITE
        para.font.size = Pt(14)
        para.font.bold = True
        para.alignment = PP_ALIGN.CENTER
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.fill.solid()
            if highlight_last and i == len(rows):
                cell.fill.fore_color.rgb = PALE_TEAL
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xEE, 0xF4, 0xF9)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(13)
            if j == 0:
                para.font.bold = True
                para.font.color.rgb = NAVY
            para.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if caption:
        cb = slide.shapes.add_textbox(Inches(0.6), Inches(6.75), Inches(12), Inches(0.5))
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.font.size = Pt(12)
        cp.font.italic = True
        cp.font.color.rgb = GREY_LT
    _footer(slide)
    return slide


def cards_slide(title, cards, kicker=None):
    """cards: list of (heading, body) rendered as a row of rounded cards."""
    slide = prs.slides.add_slide(BLANK)
    _bg(slide)
    _title_bar(slide, title, kicker)
    n = len(cards)
    gap = Inches(0.3)
    total_w = Inches(12.2)
    cw = int((total_w - gap * (n - 1)) / n)
    left0 = Inches(0.55)
    top = Inches(1.9)
    ch = Inches(4.4)
    accents = [TEAL, PURPLE, GOLD, NAVY]
    for i, (head, body) in enumerate(cards):
        l = left0 + i * (cw + gap)
        _card(slide, l, top, cw, ch)
        _rect(slide, l, top, cw, Inches(0.12), accents[i % len(accents)],
              shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        hb = slide.shapes.add_textbox(l + Inches(0.25), top + Inches(0.35), cw - Inches(0.5), Inches(1.0))
        hp = hb.text_frame.paragraphs[0]
        hp.text = head
        hp.font.size = Pt(19)
        hp.font.bold = True
        hp.font.color.rgb = accents[i % len(accents)]
        bb = slide.shapes.add_textbox(l + Inches(0.25), top + Inches(1.45), cw - Inches(0.5), Inches(2.7))
        btf = bb.text_frame
        btf.word_wrap = True
        bp = btf.paragraphs[0]
        bp.text = body
        bp.font.size = Pt(13)
        bp.font.color.rgb = GREY
        bp.line_spacing = 1.1
    _footer(slide)
    return slide


# ================================================================== BUILD
title_slide(
    "FloodRoute AI",
    "AI-Powered Urban Flood Risk Mapping and Emergency Route Optimization "
    "Using Machine Learning and Geospatial Intelligence",
    "Karachi Division, Pakistan  \u2022  Study period Jul\u2013Aug 2022  \u2022  "
    "100 m grid (EPSG:32642)",
)

# Agenda
slide = prs.slides.add_slide(BLANK)
_bg(slide)
_title_bar(slide, "Agenda", "what this talk covers")
_agenda = [
    "01  Introduction & Motivation",
    "02  Study Area & Data",
    "03  Data Preprocessing & EDA",
    "04  Machine Learning Models",
    "05  Flood Risk & Road Exposure",
    "06  Emergency Route Optimization",
    "07  Dashboard, Results & Limitations",
    "08  Conclusion & Future Work",
]
_bullets(slide, Inches(0.7), Inches(1.7), Inches(7.0), Inches(5.0), _agenda,
         size=18, spacing=12)
_card(slide, Inches(8.1), Inches(1.7), Inches(4.6), Inches(4.9), fill=NAVY, line=None)
gb = slide.shapes.add_textbox(Inches(8.4), Inches(2.0), Inches(4.0), Inches(4.4))
gtf = gb.text_frame
gtf.word_wrap = True
gp = gtf.paragraphs[0]
gp.text = "PROJECT AT A GLANCE"
gp.font.size = Pt(14)
gp.font.bold = True
gp.font.color.rgb = GOLD
for line in ["4 ML classifiers", "242,829 road segments", "2 flood-risk rasters",
             "Shortest vs. risk-aware routing", "Interactive GIS dashboard",
             "IEEE-style paper + PPTX"]:
    pp = gtf.add_paragraph()
    pp.text = "\u25AA  " + line
    pp.font.size = Pt(13)
    pp.font.color.rgb = WHITE
    pp.space_before = Pt(8)
_footer(slide)

# ---- Section 01
section_slide("01", "Introduction & Motivation",
              "Why urban flood risk mapping and risk-aware routing matter for Karachi")

two_col_slide(
    "Introduction",
    [
        "Karachi is a coastal megacity exposed to monsoon and pluvial flooding.",
        "Roads are lifelines for emergency response and daily mobility.",
        "FloodRoute AI fuses satellite, rainfall, elevation, land cover,",
        "historical flood labels, and OpenStreetMap roads on one grid.",
        "Goal: transparent relative flood-risk maps and risk-aware routes.",
    ],
    MAPS / "karachi_flood_data_coverage.png",
    caption="Karachi Division study area \u2014 100 m grid, 929 \u00D7 998 pixels.",
    kicker="context",
)

kpi_slide(
    "Problem Statement",
    [
        ("Fragmented", "Flood data lives in silos", "rarely on a common grid"),
        ("Distance-only", "Routing ignores flood", "exposure of road segments"),
        ("Opaque", "Black-box risk is hard", "to trust for decisions"),
        ("Prototype", "Need an honest, integrated", "decision-support tool"),
    ],
    bullets=[
        "No single aligned dataset links flood susceptibility to the road network.",
        "Emergency routing minimizes distance, not modeled flood exposure.",
        "Decision-makers need transparent, explainable, reproducible outputs.",
    ],
    kicker="motivation",
)

cards_slide(
    "Research Objectives",
    [
        ("01  Align", "Build a 100 m multi-source feature stack in EPSG:32642."),
        ("02  Model", "Derive event labels; train 4 ML classifiers with spatial CV."),
        ("03  Map", "Produce flood probability and relative-risk class rasters."),
        ("04  Route", "Score OSM road exposure; compare shortest vs. risk routes."),
    ],
    kicker="objectives",
)

# ---- Section 02
section_slide("02", "Study Area & Data",
              "Seven open datasets aligned to a single 100 m analysis grid")

image_slide(
    "Study Area & Data Coverage",
    MAPS / "karachi_flood_data_coverage.png",
    caption="Karachi Division; 100 m grid, EPSG:32642, 929 \u00D7 998.",
    insights=[
        "Coastal megacity, ~16M people",
        "Monsoon Jul\u2013Aug 2022 focus",
        "333,445 valid pixels (~94%)",
        "7 open data sources fused",
    ],
    kicker="study area",
)

table_slide(
    "Dataset Sources",
    ["Source", "Dataset", "Role in model"],
    [
        ["Sentinel-1 SAR", "COPERNICUS/S1_GRD", "Surface-water context"],
        ["Rainfall", "UCSB-CHG / CHIRPS DAILY", "Predictor"],
        ["Elevation", "USGS / SRTMGL1_003", "Elevation & slope"],
        ["Land cover", "GOOGLE / Dynamic World V1", "Predictor (one-hot)"],
        ["Surface water", "JRC / GSW 1.4", "Water occurrence"],
        ["Historical floods", "TU Wien (zvvmh-nan78)", "Event labels"],
        ["Roads", "OpenStreetMap (cached)", "Exposure & routing"],
    ],
    caption="All sources resampled and aligned to the 100 m EPSG:32642 grid.",
    kicker="data",
)

two_col_slide(
    "Data Preprocessing",
    [
        "Aligned 100 m grid; 333,445 valid pixels (~94%).",
        "Sentinel-1 VV/VH excluded (circular with flood labels).",
        "Land cover one-hot encoded; NoData masked out.",
        "Event labels: 2,539 flood / 143,567 no-flood.",
        "Class prevalence only 1.74% \u2014 strong imbalance.",
    ],
    GRAPHS / "Landcover_class_distribution.png",
    caption="Land-cover class distribution across the grid.",
    kicker="preprocessing",
    img_side="left",
)

# ---- Section 03 (EDA)
section_slide("03", "Exploratory Data Analysis",
              "Predictor distributions that shaped feature engineering")

two_col_slide(
    "EDA \u2014 Rainfall",
    [
        "62 daily CHIRPS images (Jul\u2013Aug 2022).",
        "Total rainfall 435\u2013562 mm over the period.",
        "Mean ~504 mm; spatially concentrated.",
        "Heavy tails motivate nonlinear models.",
    ],
    GRAPHS / "Rainfall_mm_distribution.png",
    caption="Rainfall (mm) distribution.",
    kicker="eda",
)

two_col_slide(
    "EDA \u2014 Elevation & Slope",
    [
        "Elevation -15 m to 536 m (mean ~111 m).",
        "Slope 0\u00B0 to 54\u00B0 (mean ~2.6\u00B0).",
        "Low-lying coastal belt is flood-prone.",
        "Slope derived from SRTM DEM.",
    ],
    GRAPHS / "Elevation_m_distribution.png",
    caption="Elevation (m) distribution.",
    kicker="eda",
    img_side="left",
)

image_slide(
    "Methodology Workflow",
    GRAPHS / "workflow_diagram.png",
    caption="End-to-end FloodRoute AI pipeline.",
    kicker="methodology",
)

# ---- Section 04 (ML)
section_slide("04", "Machine Learning",
              "Four classifiers with geographically separated spatial cross-validation")

cards_slide(
    "Machine Learning Models",
    [
        ("Logistic Regression", "Standardized, class-balanced linear baseline."),
        ("Random Forest", "150 trees, max depth 20, bagging."),
        ("Extra Trees", "Spatially tuned, randomized splits."),
        ("Hist Gradient Boosting", "150 iters, lr 0.08, 15 leaves \u2014 best."),
    ],
    kicker="models",
)

two_col_slide(
    "Spatial Validation Strategy",
    [
        "3000 m spatial blocks keep train/test geographically apart.",
        "Prevents spatial autocorrelation from inflating scores.",
        "PR-AUC is the primary metric (severe class imbalance).",
        "Accuracy is high but misleading \u2014 report PR-AUC + recall.",
        "Best model selected by PR-AUC on spatial holdout.",
    ],
    GRAPHS / "ml_model_comparison.png",
    caption="Model comparison across metrics.",
    kicker="validation",
)

comp = pd.read_csv(REPORTS / "ml_model_comparison.csv")
table_slide(
    "Model Comparison (Spatial Holdout)",
    ["Model", "Acc", "Prec", "Recall", "F1", "PR-AUC", "ROC-AUC"],
    [[r["Model"], f"{r['Accuracy']:.3f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
      f"{r['F1_Score']:.3f}", f"{r['PR_AUC']:.3f}", f"{r['ROC_AUC']:.3f}"]
     for _, r in comp.iterrows()],
    caption="Best by PR-AUC: Hist Gradient Boosting (0.226).",
    highlight_last=False,
    kicker="results",
)

# Explainability
two_col_slide(
    "Explainability \u2014 Feature Importance",
    [
        "Tree importance (HGB):",
        "Elevation 0.30, Rainfall 0.28,",
        "Water occurrence 0.25, Slope 0.12.",
        "Land cover contributes modestly.",
        "Permutation + SHAP confirm the ranking.",
    ],
    GRAPHS / "feature_importance.png",
    caption="Global feature importance.",
    kicker="explainable ai",
    img_side="left",
)

two_col_slide(
    "Explainability \u2014 Permutation & SHAP",
    [
        "Permutation importance (held-out):",
        "Water occurrence #1, then Elevation,",
        "then Rainfall \u2014 consistent story.",
        "SHAP summary shows direction of effects.",
        "Low elevation + high water + rain \u2192 risk.",
    ],
    GRAPHS / "permutation_importance.png",
    caption="Permutation importance (mean / std).",
    kicker="explainable ai",
)

# ---- Section 05 (Results)
section_slide("05", "Flood Risk & Road Exposure",
              "From probability rasters to road-segment risk classification")

image_slide(
    "Flood Probability Map",
    MAPS / "karachi_flood_probability_map.png",
    caption="Modeled 2022 flood-label probability (not a forecast).",
    insights=[
        "Mean probability ~0.19",
        "High-risk belt along coast",
        "Low-lying + high rainfall",
        "Model estimate, not forecast",
    ],
    kicker="results",
)

image_slide(
    "Relative Flood Risk",
    MAPS / "karachi_relative_flood_risk_map.png",
    caption="Relative-risk quartile classes (spatial, not absolute).",
    insights=[
        "Quartiles of probability",
        "4 relative classes",
        "Highlights priority zones",
        "Not calibrated danger",
    ],
    kicker="results",
)

kpi_slide(
    "Road Flood Exposure",
    [
        ("242,829", "valid road segments", "scored for flood exposure"),
        ("79,913", "High-risk segments", "~33% of network"),
        ("91,270", "Medium-risk", "~38% of network"),
        ("0.239", "high-risk threshold", "mean segment probability"),
    ],
    bullets=[
        "52,264 cached OSM ways \u2192 242,829 valid segments.",
        "Each segment sampled for mean flood probability.",
        "Classified: Very Low / Low / Medium / High.",
        "Risk is a model-derived heuristic, not a verified closure.",
    ],
    kicker="exposure",
)

two_col_slide(
    "Road Exposure Map",
    [
        "Roads colored by modeled flood-risk class.",
        "High-risk corridors cluster in low-lying areas.",
        "Exposure feeds the routing cost function.",
        "Heuristic \u2014 no live water depth or closures.",
    ],
    MAPS / "karachi_road_flood_exposure.png",
    caption="Road segments by flood-risk category.",
    kicker="exposure",
    img_side="left",
)

# ---- Section 06 (Routing)
section_slide("06", "Emergency Route Optimization",
              "Shortest vs. flood-risk-penalized routes on the OSM graph")

two_col_slide(
    "Route Optimization \u2014 Method",
    [
        "Graph: 190,054 nodes, 449,197 directed edges.",
        "Dijkstra shortest path on the road graph.",
        "Risk cost = length \u00D7 (1 + 5 \u00D7 probability).",
        "Compare shortest vs. risk-weighted routes.",
        "Research prototype \u2014 not live navigation.",
    ],
    MAPS / "emergency_route_comparison.png",
    caption="Shortest vs. risk-aware route comparison.",
    kicker="routing",
)

table_slide(
    "Route Comparison Results",
    ["Origin \u2192 Destination", "Objective", "Length (m)", "Mean Prob", "High-risk share"],
    [
        ["Gulshan \u2192 Clifton", "Shortest", "15,828", "0.134", "19.2%"],
        ["Gulshan \u2192 Clifton", "Risk-weighted", "15,965", "0.124", "16.7%"],
        ["Saddar \u2192 Malir", "Shortest", "14,519", "0.154", "17.3%"],
        ["Saddar \u2192 Malir", "Risk-weighted", "14,831", "0.143", "15.6%"],
    ],
    caption="Risk-aware routes are slightly longer but lower modeled exposure.",
    kicker="results",
)

# ---- Section 07
section_slide("07", "System, Results & Limitations",
              "Interactive dashboard, headline results, and honest caveats")

cards_slide(
    "Interactive Dashboard",
    [
        ("Home", "Overview, study area, key stats and navigation hub."),
        ("Risk Maps", "Flood probability, relative risk, historical layers."),
        ("Roads & Routes", "Segment exposure, shortest vs. risk routing."),
        ("ML & Reports", "Model metrics, explainability, downloads."),
    ],
    kicker="dashboard",
)

kpi_slide(
    "Headline Results",
    [
        ("0.226", "best PR-AUC", "Hist Gradient Boosting"),
        ("0.853", "ROC-AUC", "best model"),
        ("242,829", "road segments", "scored for exposure"),
        ("2", "route objectives", "shortest vs. risk-aware"),
    ],
    bullets=[
        "Transparent relative-risk maps from open data + ML + GIS.",
        "Risk-aware routes trade small extra length for lower exposure.",
        "Explainable: elevation, rainfall, water occurrence dominate.",
    ],
    kicker="results",
)

two_col_slide(
    "Limitations",
    [
        "Probabilities estimate 2022 labels \u2014 not forecasts.",
        "Class 0 = not detected, not confirmed dry ground.",
        "Predictions outside label coverage extrapolate.",
        "Risk classes are quartiles, not absolute thresholds.",
        "Routing ignores live traffic, closures, water depth.",
    ],
    GRAPHS / "best_model_confusion_matrix.png",
    caption="Best model confusion matrix (spatial holdout).",
    kicker="limitations",
    img_side="left",
)

cards_slide(
    "Future Work",
    [
        ("More Data", "More flood events and independent ground validation."),
        ("Calibration", "Calibrated thresholds and uncertainty quantification."),
        ("Live Inputs", "Forecast rainfall, live traffic and closures."),
        ("Routing", "Time-dependent and multi-modal emergency routing."),
    ],
    kicker="future work",
)

two_col_slide(
    "Conclusion",
    [
        "Open data + ML + GIS yield transparent flood-risk maps.",
        "Risk-aware routing offers modeled planning alternatives.",
        "Explainable AI builds trust in model outputs.",
        "FloodRoute AI is a research & decision-support prototype.",
    ],
    MAPS / "karachi_relative_flood_risk_map.png",
    caption="Relative flood-risk map \u2014 decision-support output.",
    kicker="conclusion",
)

table_slide(
    "References",
    ["#", "Source"],
    [
        ["1", "ESA Copernicus Sentinel-1 (2022)."],
        ["2", "Funk et al. (2015), CHIRPS, Scientific Data."],
        ["3", "Farr et al. (2007), SRTM, Reviews of Geophysics."],
        ["4", "Pekel et al. (2016), JRC GSW, Nature."],
        ["5", "Brown et al. (2022), Dynamic World, NeurIPS."],
        ["6", "OpenStreetMap contributors (ODbL)."],
        ["7", "Breiman (2001); Geurts et al. (2006); Friedman (2001)."],
        ["8", "Lundberg & Lee (2017), SHAP; Pedregosa et al. (2011)."],
    ],
    kicker="references",
)

# Thank-you
slide = prs.slides.add_slide(BLANK)
_bg(slide, NAVY)
_rect(slide, 0, Inches(3.2), SW, Inches(0.09), PURPLE)
_rect(slide, 0, Inches(3.29), Inches(4.5), Inches(0.09), GOLD)
box = slide.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(11.6), Inches(1.6))
p = box.text_frame.paragraphs[0]
p.text = "Thank You"
p.font.size = Pt(50)
p.font.bold = True
p.font.color.rgb = WHITE
box2 = slide.shapes.add_textbox(Inches(0.9), Inches(3.7), Inches(11.6), Inches(1.2))
p2 = box2.text_frame.paragraphs[0]
p2.text = "FloodRoute AI \u2014 Questions & Discussion"
p2.font.size = Pt(22)
p2.font.color.rgb = RGBColor(0xBF, 0xD7, 0xE6)
box3 = slide.shapes.add_textbox(Inches(0.9), Inches(6.3), Inches(11.6), Inches(0.6))
p3 = box3.text_frame.paragraphs[0]
p3.text = "Research & decision-support prototype \u2014 not a live flood forecast."
p3.font.size = Pt(13)
p3.font.color.rgb = RGBColor(0x8F, 0xB4, 0xC9)

prs.save(str(OUT))
print("Presentation:", OUT)
print("Slides:", len(prs.slides._sldIdLst))