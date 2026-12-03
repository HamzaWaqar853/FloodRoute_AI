"""Page 4 - Road Flood Exposure (interactive large network via pydeck)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import pydeck as pdk
import streamlit as st

from components.ui import metric_card, page_header, risk_legend, section_bar
from utils.data_access import image_path, load_roads, roads_for_pydeck

st.set_page_config(page_title="Road Flood Exposure", page_icon="🛣️", layout="wide")
page_header(
    "Road Flood Exposure",
    "OSM road segments colored by modeled flood exposure (2022 model)",
)

gdf = load_roads()

section_bar("Filters")
highway_types = sorted(gdf["highway"].dropna().unique().tolist())
risk_classes = ["Very Low", "Low", "Medium", "High"]

sel_highway = st.multiselect("Road type", highway_types, default=highway_types)
sel_risk = st.multiselect("Risk class", risk_classes, default=risk_classes)

subset = gdf[gdf["highway"].isin(sel_highway) & gdf["risk_class"].isin(sel_risk)]
st.caption(
    f"Showing {len(subset):,} of {len(gdf):,} segments. The interactive layer "
    "is capped for browser performance; the GeoPackage holds the full network."
)

paths, colors = roads_for_pydeck(subset)

if paths:
    layer = pdk.Layer(
        "PathLayer",
        data=[{"path": p, "color": c} for p, c in zip(paths, colors)],
        get_path="path",
        get_color="color",
        width_min_pixels=1,
        pickable=False,
    )
    view = pdk.ViewState(longitude=67.05, latitude=24.86, zoom=10, pitch=0)
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style="carto-voyager",
        tooltip={"text": "Karachi road flood exposure"},
    ))

st.markdown(risk_legend(), unsafe_allow_html=True)

section_bar("Exposure statistics")
counts = gdf["risk_class"].value_counts()
c1, c2, c3, c4 = st.columns(4)
metric_card("Total segments", f"{len(gdf):,}")
metric_card("High risk", f"{int(counts.get('High', 0)):,}")
metric_card("Medium risk", f"{int(counts.get('Medium', 0)):,}")
metric_card("Mean probability", f"{gdf['mean_probability'].mean():.4f}")

import pandas as pd
table = counts.reindex(risk_classes).fillna(0).astype(int).rename_axis("Risk class").reset_index(name="Segments")
st.dataframe(table, use_container_width=True)

img = image_path("karachi_road_flood_exposure.png")
if img:
    with st.expander("Static road exposure map (full network)"):
        st.image(str(img), use_container_width=True)

with st.expander("Method and limitations"):
    st.markdown(
        """
- Road geometry reconstructed from cached OSM nodes/ways, clipped to Karachi
  Division and transformed to EPSG:32642.
- Each segment's mean modeled flood probability is sampled from the probability
  raster; relative-risk classes use fixed probability thresholds.
- The risk score is a **model-derived heuristic**, not a verified road closure
  or water-depth measurement.
"""
    )