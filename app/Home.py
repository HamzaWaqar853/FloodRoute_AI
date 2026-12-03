r"""FloodRoute AI - Home / Overview page.

Run with:
    .\venv\Scripts\python.exe -m streamlit run app\Home.py
"""

from __future__ import annotations

import streamlit as st

from components.ui import hero, metric_card, section_bar

st.set_page_config(
    page_title="FloodRoute AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

hero(
    "FloodRoute AI 🌊",
    "AI-Powered Urban Flood Risk Mapping and Emergency Route Optimization "
    "Using Machine Learning and Geospatial Intelligence — Karachi, Pakistan",
)

st.info(
    "Academic research & decision-support prototype. Not a certified emergency "
    "navigation system and not a live flood forecast."
)

section_bar("Key project statistics")
c1, c2, c3, c4 = st.columns(4)
metric_card("Study area", "Karachi", "Division, Pakistan")
metric_card("Analysis grid", "929 × 998", "100 m · EPSG:32642")
metric_card("Flood prevalence", "1.74%", "among observed pixels")
metric_card("Best model PR-AUC", "0.226", "Hist Gradient Boosting")

section_bar("What this project does")
st.markdown(
    """
1. **Map flood risk** — which areas are relatively more flood-prone.
2. **Road exposure** — which roads are exposed to modeled flood risk.
3. **Route optimization** — shortest vs. flood-risk-aware emergency routes.
4. **Explain** — which factors (rainfall, elevation, water) drive predictions.
"""
)

section_bar("Available datasets")
st.markdown(
    """
| Source | Dataset | Use |
|---|---|---|
| Sentinel-1 SAR | COPERNICUS/S1_GRD | Surface-water context |
| Rainfall | UCSB-CHG/CHIRPS/DAILY | Predictor |
| Elevation | USGS/SRTMGL1_003 | Elevation & slope |
| Land cover | GOOGLE/DYNAMICWORLD/V1 | Predictor |
| Surface water | JRC/GSW1_4/GlobalSurfaceWater | Water occurrence |
| Historical floods | TU Wien (zvvmh-nan78) | Event labels |
| Roads | OpenStreetMap (cached) | Exposure & routing |
"""
)

section_bar("How to use the dashboard")
st.markdown(
    "Use the **sidebar** to open each module: Flood Risk Map · Historical Flood "
    "Analysis · Machine Learning · Road Flood Exposure · Route Optimization · "
    "Data & Reports."
)

st.caption(
    "All probabilities are model estimates linked to 2022 event labels — not "
    "forecasts of future flooding."
)