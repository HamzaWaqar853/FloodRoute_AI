r"""Generate the FloodRoute AI research paper.

Produces two artefacts from a single content source so they never diverge:

- reports/FloodRoute_AI_Research_Paper.pdf   (reportlab, IEEE-style)
- reports/FloodRoute_AI_Research_Paper.md    (editable source)

Run with:
    .\venv\Scripts\python.exe src\generate_paper.py

All numbers are read from the real project reports; no results are invented.
References are limited to verifiable data and method sources.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MAPS = ROOT / "outputs" / "maps"
GRAPHS = ROOT / "outputs" / "graphs"

PDF_PATH = REPORTS / "FloodRoute_AI_Research_Paper.pdf"
MD_PATH = REPORTS / "FloodRoute_AI_Research_Paper.md"

TITLE = (
    "FloodRoute AI: Machine Learning-Based Urban Flood Susceptibility Mapping "
    "and Risk-Aware Emergency Route Optimization in Karachi, Pakistan"
)


def load_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "ml_model_comparison.csv")


def make_workflow_diagram(path: Path) -> None:
    steps = [
        "Data collection\n(S1, CHIRPS, SRTM,\nDynamic World, JRC GSW,\nTU Wien, OSM)",
        "Preprocessing\n(100 m grid,\nEPSG:32642,\nalignment)",
        "Event labels\n(flood / no-flood /\nunobserved)",
        "Feature\nengineering\n(one-hot land cover)",
        "ML training\n(4 models,\nspatial CV)",
        "Probability &\nrelative-risk\nmaps",
        "Road exposure\n(OSM graph)",
        "Route\noptimization\n(shortest vs risk)",
        "Dashboard &\nreporting",
    ]
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, text in enumerate(steps):
        box = FancyBboxPatch(
            (i + 0.08, 0.15), 0.84, 0.7,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.2, edgecolor="#0b3d5c", facecolor="#e8f1f8",
        )
        ax.add_patch(box)
        ax.text(i + 0.5, 0.5, text, ha="center", va="center", fontsize=7.5)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch(
                (i + 0.92, 0.5), (i + 1.08, 0.5),
                arrowstyle="-|>", mutation_scale=12, color="#1f7a8c",
            ))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_blocks() -> list[tuple]:
    comp = load_comparison()
    best = comp.iloc[0]
    rows = comp[["Model", "Accuracy", "Precision", "Recall", "F1_Score", "PR_AUC", "ROC_AUC"]].copy()
    table_rows = [[r["Model"]] + [f"{r[c]:.4f}" for c in
                  ["Accuracy", "Precision", "Recall", "F1_Score", "PR_AUC", "ROC_AUC"]]
                  for _, r in rows.iterrows()]

    B: list[tuple] = []
    B.append(("title", TITLE))
    B.append(("subtitle", "An academic research and decision-support prototype"))
    B.append(("h1", "Abstract"))
    B.append(("p",
        "Urban flooding in Karachi Division, Pakistan, causes recurrent disruption, yet "
        "fine-grained, data-driven flood susceptibility and risk-aware routing tools remain "
        "scarce. This paper presents FloodRoute AI, an integrated geospatial and machine-learning "
        "system that combines Sentinel-1 SAR context, CHIRPS rainfall, SRTM elevation, Dynamic "
        "World land cover, JRC Global Surface Water occurrence, historical flood-event labels, and "
        "OpenStreetMap road networks. A 100 m analysis grid (EPSG:32642; 929 x 998) is used to "
        "train four classifiers (Logistic Regression, Random Forest, Extra Trees, and Hist Gradient "
        "Boosting) with spatially separated validation. Hist Gradient Boosting achieves the best "
        f"PR-AUC ({best['PR_AUC']:.4f}) and ROC-AUC ({best['ROC_AUC']:.4f}) on the imbalanced "
        "event-occurrence target. Model estimates are mapped as flood probability and relative-risk "
        "classes, propagated to road segments, and used to compare shortest-distance and "
        "risk-penalized emergency routes. FloodRoute AI is a research prototype: its probabilities "
        "are model estimates associated with 2022 event labels, not forecasts of future flooding, "
        "and its routes are modeled alternatives, not guaranteed safe paths."))
    B.append(("keywords",
        "flood susceptibility; machine learning; geospatial intelligence; OpenStreetMap; "
        "route optimization; Karachi; remote sensing; SHAP"))

    B.append(("h1", "Introduction"))
    B.append(("p",
        "Karachi is a coastal megacity exposed to intense monsoon rainfall, storm surges, and "
        "pluvial flooding. Rapid, uneven urbanization increases impervious surfaces and strains "
        "drainage, while road networks are the lifelines for emergency response. Anticipating "
        "which areas are relatively more flood-prone, and which roads are exposed, can support "
        "planning and preparedness. This work develops a reproducible pipeline that turns open "
        "satellite and crowd-sourced data into flood susceptibility maps and risk-aware route "
        "alternatives, delivered through an interactive dashboard."))

    B.append(("h1", "Problem Statement"))
    B.append(("p",
        "Existing flood information for Karachi is fragmented and rarely aligned to a common "
        "spatial grid. Emergency routing typically minimizes distance or time and ignores modeled "
        "flood exposure. There is a need for an integrated, transparent, and honest decision-support "
        "prototype that (i) maps relative flood susceptibility from multi-source geospatial data, "
        "(ii) quantifies road exposure, and (iii) compares conventional and risk-aware routes while "
        "clearly stating scientific limitations."))

    B.append(("h1", "Research Objectives"))
    B.append(("bullets", [
        "Build an aligned 100 m multi-source feature stack for Karachi Division.",
        "Derive historical flood-event labels and train four machine-learning classifiers with spatial validation.",
        "Generate flood probability and relative-risk maps from the best model.",
        "Reconstruct the OSM road network and estimate segment-level flood exposure.",
        "Compare shortest-distance and flood-risk-penalized routes for emergency planning.",
        "Deliver an interactive dashboard and reproducible documentation.",
    ]))

    B.append(("h1", "Study Area"))
    B.append(("p",
        "The study area is Karachi Division, Pakistan. The analysis grid uses EPSG:32642 "
        "(WGS 84 / UTM zone 42N) at 100 m resolution with 929 x 998 cells and approximately "
        "354,638 boundary pixels. The July-August 2022 period is used for the satellite and "
        "rainfall analysis."))

    B.append(("h1", "Related Work"))
    B.append(("p",
        "Machine-learning flood susceptibility mapping has been widely studied using topographic, "
        "hydrologic, and remote-sensing predictors and tree-ensemble classifiers. Global flood-risk "
        "frameworks and surface-water archives provide large-scale context, while crowd-sourced road "
        "data enables network-level exposure analysis. FloodRoute AI differs by integrating these "
        "layers into a single, transparent pipeline for Karachi and by explicitly separating modeled "
        "event-label probability from real-world hazard, with route optimization presented as a "
        "research prototype rather than a navigation service."))

    B.append(("h1", "Dataset Description"))
    B.append(("table",
        ["Source", "Dataset", "Role"],
        [
            ["Sentinel-1 SAR", "COPERNICUS/S1_GRD", "Surface-water context (VV/VH excluded from model)"],
            ["Rainfall", "UCSB-CHG/CHIRPS/DAILY", "Rainfall predictor"],
            ["Elevation", "USGS/SRTMGL1_003", "Elevation and slope predictors"],
            ["Land cover", "GOOGLE/DYNAMICWORLD/V1", "Land-cover predictor"],
            ["Surface water", "JRC/GSW1_4/GlobalSurfaceWater", "Water-occurrence predictor"],
            ["Historical floods", "TU Wien (record zvvmh-nan78)", "Event-occurrence labels"],
            ["Roads", "OpenStreetMap (cached)", "Road exposure and routing"],
        ]))

    B.append(("h1", "Data Preprocessing"))
    B.append(("p",
        "All predictors are resampled and aligned to the 100 m EPSG:32642 grid. Valid predictor "
        "pixels number 333,445 (about 94.0% of boundary coverage). Sentinel-1 VV/VH are retained "
        "for context but excluded from the model to reduce circular validation, because the "
        "historical flood masks are themselves Sentinel-1-derived. NoData values are masked and "
        "categorical land cover is one-hot encoded."))

    B.append(("h1", "Methodology"))
    B.append(("p",
        "The workflow (Figure 1) proceeds from data collection and preprocessing through event "
        "labeling, feature engineering, model training, probability and risk mapping, road exposure, "
        "and route optimization."))
    B.append(("image", str(GRAPHS / "workflow_diagram.png"), "Figure 1. FloodRoute AI workflow."))

    B.append(("h1", "Feature Engineering"))
    B.append(("p",
        "Five predictors are used: rainfall, elevation, slope, land-cover class, and water "
        "occurrence. Land cover is treated as categorical and one-hot encoded; the remaining "
        "predictors are continuous. Slope is derived from the SRTM elevation. The final model "
        "feature matrix matches the exact training column order at inference time."))

    B.append(("h1", "Machine Learning Models"))
    B.append(("p",
        "Four classifiers are compared: Logistic Regression (standardized, class-balanced), Random "
        "Forest (150 trees, depth 20, balanced sub-sampling), Extra Trees (spatially tuned), and "
        "Hist Gradient Boosting (150 iterations, learning rate 0.08, 15 leaves, L2 regularization, "
        "balanced sample weights). Given the ~1.74% flood prevalence, PR-AUC is treated as the "
        "primary metric."))

    B.append(("h1", "Hyperparameter Tuning"))
    B.append(("p",
        "Extra Trees hyperparameters (n_estimators, max_features, min_samples_leaf) are selected by "
        "an inner spatially separated validation split maximizing PR-AUC. Hist Gradient Boosting and "
        "Random Forest use fixed, documented configurations. Class imbalance is handled through "
        "balanced class or sample weights."))

    B.append(("h1", "Experimental Setup"))
    B.append(("p",
        "Validation uses geographically separated 3000 m spatial blocks (GroupShuffleSplit) so that "
        "nearby pixels do not appear in both training and testing, reducing spatial leakage. Metrics "
        "reported are accuracy, precision, recall, F1, PR-AUC, and ROC-AUC."))

    B.append(("h1", "Results and Evaluation"))
    B.append(("p",
        "Table I reports the four-model comparison on the spatial holdout. Hist Gradient Boosting "
        "achieves the highest PR-AUC and ROC-AUC, while tree ensembles achieve high accuracy due to "
        "the dominant no-flood class. Logistic Regression yields the highest recall but low precision."))
    B.append(("table",
        ["Model", "Accuracy", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"],
        table_rows))
    B.append(("caption", "Table I. Model comparison on the spatial holdout (2022 event labels)."))
    B.append(("image", str(GRAPHS / "ml_model_comparison.png"), "Figure 2. Model performance comparison."))
    B.append(("image", str(GRAPHS / "best_model_confusion_matrix.png"),
              "Figure 3. Confusion matrix of the best model."))

    B.append(("h1", "Flood Susceptibility Mapping"))
    B.append(("p",
        "The best model is applied to all valid pixels to produce a flood probability surface "
        "(minimum 0.0021, mean 0.1908, median 0.1535, maximum 0.9929). Relative-risk classes are "
        "spatial quartiles (Q25 = 0.0790, Q50 = 0.1535, Q75 = 0.2391) and are not calibrated "
        "absolute danger thresholds."))
    B.append(("image", str(MAPS / "karachi_flood_probability_map.png"),
              "Figure 4. Modeled 2022 flood-label probability."))
    B.append(("image", str(MAPS / "karachi_relative_flood_risk_map.png"),
              "Figure 5. Relative-risk quartile classes."))

    B.append(("h1", "Road Flood Exposure Analysis"))
    B.append(("p",
        "Road geometries are reconstructed from cached OSM nodes and ways, clipped to Karachi "
        "Division, transformed to EPSG:32642, and sampled against the probability raster. Each "
        "segment receives a mean modeled probability and a relative-risk class. The analysis yields "
        "242,829 valid segments; 7,849 lie outside the boundary and 7,024 lack valid probability. "
        "The risk score is a model-derived heuristic, not a verified closure or water depth."))
    B.append(("image", str(MAPS / "karachi_road_flood_exposure.png"),
              "Figure 6. Road flood exposure by relative-risk class."))

    B.append(("h1", "Emergency Route Optimization"))
    B.append(("p",
        "Two objectives are solved with Dijkstra's algorithm on the reconstructed graph: minimum "
        "length, and minimum risk-weighted cost defined as length multiplied by (1 + 5 x probability). "
        "Points are snapped to the largest connected component and snap distances are reported. "
        "Table II summarizes two connected scenarios; the risk-aware route is slightly longer but "
        "reduces modeled exposure."))
    B.append(("table",
        ["Scenario", "Objective", "Length (m)", "Mean prob.", "High-risk share"],
        [
            ["Gulshan to Clifton", "Shortest", "15828.2", "0.1343", "0.1919"],
            ["Gulshan to Clifton", "Risk-aware", "15964.5", "0.1237", "0.1670"],
            ["Saddar to Malir", "Shortest", "14518.5", "0.1540", "0.1732"],
            ["Saddar to Malir", "Risk-aware", "14830.6", "0.1427", "0.1559"],
        ]))
    B.append(("caption", "Table II. Route comparison for connected scenarios."))
    B.append(("image", str(MAPS / "emergency_route_comparison.png"),
              "Figure 7. Shortest vs. risk-aware route comparison."))
    B.append(("p",
        "The risk-weighted cost is a distance penalty, not travel time. One-way restrictions are "
        "respected, so some directed origin-destination pairs are genuinely unreachable and are "
        "reported as such rather than fabricated."))

    B.append(("h1", "Discussion"))
    B.append(("p",
        "The results demonstrate that open, multi-source geospatial data can produce transparent "
        "relative flood-susceptibility surfaces and plausible risk-aware route alternatives. "
        "Explainability (permutation importance and SHAP) shows water occurrence, elevation, and "
        "rainfall as the dominant correlates, consistent with physical expectations, but these are "
        "associational, not causal."))

    B.append(("h1", "Limitations"))
    B.append(("bullets", [
        "Probabilities are model estimates of 2022 event labels, not forecasts of future flooding.",
        "Class 0 denotes flood not detected in available observations, not confirmed dry ground.",
        "Predictions outside label coverage are spatial extrapolations.",
        "Relative-risk classes are quartiles, not calibrated absolute thresholds.",
        "Road risk is a heuristic; no live traffic, closures, or water depth are used.",
        "Spatial validation reduces but does not eliminate spatial autocorrelation.",
    ]))

    B.append(("h1", "Future Work"))
    B.append(("bullets", [
        "Incorporate additional flood events and independent ground validation.",
        "Add calibrated probability thresholds and uncertainty quantification.",
        "Integrate live or forecast rainfall and traffic data where available.",
        "Extend routing to multi-modal and time-dependent scenarios.",
    ]))

    B.append(("h1", "Conclusion"))
    B.append(("p",
        "FloodRoute AI integrates remote sensing, machine learning, and geospatial network analysis "
        "into a reproducible prototype for Karachi. It produces honest, well-documented relative "
        "flood-susceptibility maps and risk-aware route comparisons, and it states its limitations "
        "explicitly. It is a decision-support and research tool, not a certified emergency system."))

    B.append(("h1", "References"))
    B.append(("refs", [
        "European Space Agency, Copernicus Sentinel-1 (COPERNICUS/S1_GRD).",
        "Funk et al., \"The climate hazards infrared precipitation with stations (CHIRPS),\" Scientific Data, 2015.",
        "Farr et al., \"Elevation data from the Shuttle Radar Topography Mission,\" Reviews of Geophysics, 2007.",
        "Pekel et al., \"High-resolution mapping of global surface water and its long-term changes,\" Nature, 2016.",
        "Brown et al., \"Dynamic World, near real-time global 10 m land use land cover dataset,\" NeurIPS Datasets, 2022.",
        "OpenStreetMap contributors, OpenStreetMap data (ODbL).",
        "L. Breiman, \"Random Forests,\" Machine Learning, 2001.",
        "P. Geurts, D. Ernst, L. Wehenkel, \"Extremely randomized trees,\" Machine Learning, 2006.",
        "J. H. Friedman, \"Greedy function approximation: a gradient boosting machine,\" Annals of Statistics, 2001.",
        "S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" NeurIPS, 2017.",
        "F. Pedregosa et al., \"Scikit-learn: machine learning in Python,\" JMLR, 2011.",
    ]))
    return B


# --------------------------------------------------------------------------
# Markdown renderer
# --------------------------------------------------------------------------

def render_markdown(blocks: list[tuple]) -> str:
    out: list[str] = []
    for block in blocks:
        kind = block[0]
        if kind == "title":
            out.append(f"# {block[1]}\n")
        elif kind == "subtitle":
            out.append(f"*{block[1]}*\n")
        elif kind == "h1":
            out.append(f"\n## {block[1]}\n")
        elif kind == "p":
            out.append(f"{block[1]}\n")
        elif kind == "bullets":
            out.append("\n".join(f"- {item}" for item in block[1]) + "\n")
        elif kind == "keywords":
            out.append(f"**Keywords:** {block[1]}\n")
        elif kind == "table":
            _, headers, rows = block
            out.append("| " + " | ".join(headers) + " |")
            out.append("|" + "|".join(["---"] * len(headers)) + "|")
            for row in rows:
                out.append("| " + " | ".join(str(c) for c in row) + " |")
            out.append("")
        elif kind == "image":
            rel = Path(block[1]).name
            out.append(f"![{block[2]}](outputs/graphs/{rel} or outputs/maps/{rel})\n")
            out.append(f"*{block[2]}*\n")
        elif kind == "caption":
            out.append(f"*{block[1]}*\n")
        elif kind == "refs":
            for i, ref in enumerate(block[1], start=1):
                out.append(f"[{i}] {ref}")
            out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# PDF renderer
# --------------------------------------------------------------------------

def render_pdf(blocks: list[tuple]) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("t", parent=styles["Title"], fontSize=16, leading=20,
                                 textColor=colors.HexColor("#0b3d5c"), spaceAfter=6)
    subtitle_style = ParagraphStyle("st", parent=styles["Normal"], fontSize=10,
                                    alignment=1, textColor=colors.HexColor("#1f7a8c"), spaceAfter=12)
    h1_style = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=13, leading=16,
                              textColor=colors.HexColor("#0b3d5c"), spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=styles["Normal"], fontSize=9.5, leading=13.5,
                          alignment=TA_JUSTIFY, spaceAfter=6)
    caption_style = ParagraphStyle("c", parent=styles["Normal"], fontSize=8.5, leading=11,
                                   alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=8)
    ref_style = ParagraphStyle("r", parent=styles["Normal"], fontSize=8.5, leading=11.5, spaceAfter=2)

    story = []
    for block in blocks:
        kind = block[0]
        if kind == "title":
            story.append(Paragraph(block[1], title_style))
        elif kind == "subtitle":
            story.append(Paragraph(block[1], subtitle_style))
        elif kind == "h1":
            story.append(Paragraph(block[1], h1_style))
        elif kind == "p":
            story.append(Paragraph(block[1], body))
        elif kind == "keywords":
            story.append(Paragraph(f"<b>Keywords:</b> {block[1]}", body))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(f"&bull; {item}", body))
        elif kind == "table":
            _, headers, rows = block
            data = [headers] + rows
            avail = A4[0] - 2 * 2 * cm
            col_w = avail / len(headers)
            table = Table(data, colWidths=[col_w] * len(headers), repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d5c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0c4d4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f9")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]))
            story.append(table)
            story.append(Spacer(1, 6))
        elif kind == "image":
            path = Path(block[1])
            if path.exists():
                from PIL import Image as PILImage
                with PILImage.open(path) as im:
                    iw, ih = im.size
                max_w = A4[0] - 2 * 2 * cm
                ratio = ih / iw
                width = min(max_w, 16 * cm)
                height = width * ratio
                if height > 18 * cm:
                    height = 18 * cm
                    width = height / ratio
                story.append(Image(str(path), width=width, height=height))
                story.append(Paragraph(block[2], caption_style))
        elif kind == "caption":
            story.append(Paragraph(block[1], caption_style))
        elif kind == "refs":
            for i, ref in enumerate(block[1], start=1):
                story.append(Paragraph(f"[{i}] {ref}", ref_style))

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title="FloodRoute AI Research Paper", author="FloodRoute AI",
    )
    doc.build(story)


def main() -> None:
    make_workflow_diagram(GRAPHS / "workflow_diagram.png")
    blocks = build_blocks()
    MD_PATH.write_text(render_markdown(blocks), encoding="utf-8")
    render_pdf(blocks)
    print("Markdown:", MD_PATH)
    print("PDF:", PDF_PATH)


if __name__ == "__main__":
    main()