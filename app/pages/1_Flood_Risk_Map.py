"""Page 1 - Flood Risk Map (interactive)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import folium
import streamlit as st

from components.ui import (
    ESRI_TILES,
    add_place_labels,
    metric_card,
    page_header,
    render_map,
    risk_legend,
    section_bar,
)
from utils.data_access import (
    image_path,
    load_boundary,
    load_probability_overlay,
    load_risk_overlay,
)

st.set_page_config(page_title="Flood Risk Map", page_icon="🗺️", layout="wide")
page_header("Flood Risk Map", "Model-derived 2022 flood-label probability and relative risk")

boundary = load_boundary()
prob_rgba, prob_bounds = load_probability_overlay()
risk_rgba, risk_bounds = load_risk_overlay()

layer = st.radio("Map layer", ["Flood probability", "Relative-risk classes"], horizontal=True)

m = folium.Map(location=[24.86, 67.05], zoom_start=11, tiles=ESRI_TILES, attr="Esri")
folium.GeoJson(boundary, name="Karachi Division", style_function=lambda _: {
    "color": "#0b3d5c", "weight": 1.5, "fill": False,
}).add_to(m)

if layer == "Flood probability":
    folium.raster_layers.ImageOverlay(
        prob_rgba, bounds=prob_bounds, opacity=0.85,
        mercator=True, name="Flood probability",
    ).add_to(m)
else:
    folium.raster_layers.ImageOverlay(
        risk_rgba, bounds=risk_bounds, opacity=0.85,
        mercator=True, name="Relative risk",
    ).add_to(m)

folium.LayerControl().add_to(m)
add_place_labels(m)
render_map(m, 560)

st.markdown(risk_legend(), unsafe_allow_html=True)

section_bar("Map statistics")
c1, c2, c3, c4 = st.columns(4)
metric_card("Minimum", "0.0021")
metric_card("Mean", "0.1908")
metric_card("Median", "0.1535")
metric_card("Maximum", "0.9929")

section_bar("Static reference maps")
left, right = st.columns(2)
p = image_path("karachi_flood_probability_map.png")
r = image_path("karachi_relative_flood_risk_map.png")
if left.button("Show probability map", key="show_prob"):
    st.session_state["prob_shown"] = True
if p and st.session_state.get("prob_shown"):
    left.image(str(p), caption="Predicted 2022 flood-label probability", use_container_width=True)
if right.button("Show relative-risk map", key="show_risk"):
    st.session_state["risk_shown"] = True
if r and st.session_state.get("risk_shown"):
    right.image(str(r), caption="Relative-risk quartile classes", use_container_width=True)

with st.expander("How to interpret these probabilities"):
    st.markdown(
        """
- Values are the best model's estimate of the **2022 flood-event label**.
- They are **not** probabilities of future flooding.
- Relative-risk classes are spatial quartiles of this map, not calibrated
  absolute danger thresholds.
- Predictions outside historical label coverage are spatial extrapolations.
"""
    )