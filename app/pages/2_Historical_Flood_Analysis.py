"""Page 2 - Historical Flood Analysis."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import folium
import plotly.graph_objects as go
import streamlit as st

from components.ui import ESRI_TILES, add_place_labels, metric_card, page_header, render_map, section_bar
from utils.data_access import image_path, load_boundary, load_labels_overlay

st.set_page_config(page_title="Historical Flood Analysis", page_icon="📜", layout="wide")
page_header(
    "Historical Flood Analysis",
    "2022 Sentinel-1-derived event-occurrence labels",
)

boundary = load_boundary()
labels_rgba, labels_bounds = load_labels_overlay()

m = folium.Map(location=[24.86, 67.05], zoom_start=11, tiles=ESRI_TILES, attr="Esri")
folium.raster_layers.ImageOverlay(
    labels_rgba, bounds=labels_bounds, opacity=0.75, mercator=True,
    name="Event labels",
).add_to(m)
folium.GeoJson(boundary, style_function=lambda _: {"color": "#0b3d5c", "weight": 1.5, "fill": False}).add_to(m)
add_place_labels(m)
render_map(m, 520)

st.markdown(
    "**Legend:** red = flood detected in at least one valid observation; "
    "blue = no flood detected in available observations; transparent = no valid observation."
)

section_bar("Label coverage and class balance")
c1, c2, c3, c4 = st.columns(4)
metric_card("Boundary pixels", "354,638")
metric_card("Observed pixels", "146,106")
metric_card("Flood pixels", "2,539")
metric_card("Prevalence", "1.74%", "among observed pixels")

fig = go.Figure()
fig.add_trace(go.Bar(name="Pixels", x=["Observed", "Unobserved"], y=[146106, 208532],
                     marker_color=["#1f7a8c", "#c7d3dd"]))
fig.update_layout(title="Observed vs. unobserved coverage", height=320)
st.plotly_chart(fig, use_container_width=True)

fig2 = go.Figure()
fig2.add_trace(go.Bar(name="Pixels", x=["No flood (0)", "Flood (1)"], y=[143567, 2539],
                      marker_color=["#7fb3d5", "#d73027"]))
fig2.update_layout(title="Class imbalance among observed pixels", height=320)
st.plotly_chart(fig2, use_container_width=True)

img = image_path("karachi_flood_event_labels.png")
if img:
    with st.expander("Static historical label map"):
        st.image(str(img), use_container_width=True)

with st.expander("Data limitations"):
    st.markdown(
        """
- Class 0 means flood was **not detected** in available observations; it is not
  independently confirmed dry ground.
- Some pixels were observed under both flood and no-flood conditions.
- The label is an **event-occurrence** label, not a clean single-date ground truth.
- Strong class imbalance (~1.74% flood) motivates PR-AUC as the primary metric.
"""
    )