r"""Page 5 - Emergency Route Optimization (user-defined origin & destination).

Run via: streamlit run app/Home.py
"""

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
    section_bar,
)
from utils.data_access import geocode, load_boundary, load_roads

st.set_page_config(page_title="Route Optimization", page_icon="🚑", layout="wide")
page_header(
    "Route Optimization",
    "Choose any start and destination — compare shortest vs. flood-risk-aware routes",
)

from src.route_optimization import SCENARIOS, compare_coordinates, load_routing_assets


@st.cache_resource(show_spinner="Building routing graph from GraphML...")
def get_assets():
    return load_routing_assets()


assets = get_assets()

section_bar("1) Set your start and destination")
mode = st.radio("Input method", ["Search place name", "Enter coordinates"], horizontal=True)

origin_lat = origin_lon = dest_lat = dest_lon = None
origin_label = destination_label = ""

if mode == "Search place name":
    c1, c2 = st.columns(2)
    origin_text = c1.text_input("Start (area / landmark / city)", value="Gulshan-e-Iqbal, Karachi")
    dest_text = c2.text_input("Destination (area / landmark / city)", value="Clifton, Karachi")
    if st.button("Find routes", type="primary"):
        with st.spinner("Geocoding places..."):
            o = geocode(origin_text)
            d = geocode(dest_text)
        if o is None or d is None:
            st.error("Could not find one of the places. Try 'Area, Karachi' or use coordinates.")
        else:
            st.session_state["route_result"] = compare_coordinates(
                assets, o[0], o[1], d[0], d[1],
                origin_name=origin_text, destination_name=dest_text, scenario_id="custom",
            )
else:
    c1, c2, c3, c4 = st.columns(4)
    origin_lat = c1.number_input("Start lat", value=24.9200, format="%.4f")
    origin_lon = c2.number_input("Start lon", value=67.0920, format="%.4f")
    dest_lat = c3.number_input("Destination lat", value=24.8130, format="%.4f")
    dest_lon = c4.number_input("Destination lon", value=67.0300, format="%.4f")
    origin_label, destination_label = "Start", "Destination"
    if st.button("Find routes", type="primary"):
        st.session_state["route_result"] = compare_coordinates(
            assets, origin_lat, origin_lon, dest_lat, dest_lon,
            origin_name=origin_label, destination_name=destination_label, scenario_id="custom",
        )

# Quick examples
with st.expander("Or try a ready example"):
    names = {s["id"]: f"{s['origin_name']} → {s['destination_name']}" for s in SCENARIOS}
    pick = st.selectbox("Example", list(names.values()))
    if st.button("Use example"):
        s = next(x for x in SCENARIOS if names[x["id"]] == pick)
        st.session_state["route_result"] = compare_coordinates(
            assets, s["origin_lat"], s["origin_lon"], s["destination_lat"], s["destination_lon"],
            origin_name=s["origin_name"], destination_name=s["destination_name"], scenario_id=s["id"],
        )

# Handle geocode result (set on button press above)
result = st.session_state.get("route_result")

if result is None:
    st.info("Set a start and destination, then press **Find routes**.")
elif result["status"] != "ok":
    st.warning(f"{result['status']}: {result['message']}")
else:
    shortest = result["shortest"]
    risk = result["risk_weighted"]

    section_bar("2) Route comparison")
    c1, c2, c3, c4 = st.columns(4)
    metric_card("Shortest route", f"{shortest['length_m']/1000:.2f} km",
                f"mean prob {shortest['length_weighted_mean_probability']:.3f}")
    metric_card("Risk-aware route", f"{risk['length_m']/1000:.2f} km",
                f"mean prob {risk['length_weighted_mean_probability']:.3f}")
    metric_card("Extra distance", f"{result['length_difference_m']:.0f} m",
                "risk-aware vs shortest")
    metric_card("High-risk share", f"{risk['high_risk_length_share']*100:.1f}%",
                f"shortest {shortest['high_risk_length_share']*100:.1f}%")

    section_bar("3) Route map")
    boundary = load_boundary()
    o_lat, o_lon = result["origin_lat"], result["origin_lon"]
    d_lat, d_lon = result["destination_lat"], result["destination_lon"]
    m = folium.Map(location=[(o_lat + d_lat) / 2, (o_lon + d_lon) / 2],
                   zoom_start=12, tiles=ESRI_TILES, attr="Esri")

    folium.GeoJson(boundary, name="Karachi Division",
                   style_function=lambda _: {"color": "#0b3d5c", "weight": 1, "fill": False}).add_to(m)

    try:
        gdf = load_roads()
        minx, miny, maxx, maxy = result["shortest_geometry"].bounds
        pad = 0.012
        near = gdf[gdf["risk_class"] == "High"].cx[minx - pad:maxx + pad, miny - pad:maxy + pad]
        if 0 < len(near) <= 5000:
            folium.GeoJson(near.__geo_interface__, name="High-risk segments",
                           style_function=lambda _: {"color": "#d73027", "weight": 1.5, "opacity": 0.45}).add_to(m)
    except Exception:
        pass

    def _fc(geom):
        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": geom.__geo_interface__}]}

    folium.GeoJson(_fc(result["shortest_geometry"]), name="Shortest route",
                   style_function=lambda _: {"color": "#1b4f72", "weight": 6, "opacity": 0.95},
                   tooltip="Shortest route").add_to(m)
    folium.GeoJson(_fc(result["risk_geometry"]), name="Risk-aware route",
                   style_function=lambda _: {"color": "#196f3d", "weight": 6, "opacity": 0.95,
                                             "dashArray": "10,8"},
                   tooltip="Risk-aware route").add_to(m)

    folium.Marker([o_lat, o_lon], tooltip="Start", popup=result["origin_name"],
                  icon=folium.Icon(color="green", icon="play", prefix="fa")).add_to(m)
    folium.Marker([d_lat, d_lon], tooltip="Destination", popup=result["destination_name"],
                  icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    add_place_labels(m)
    m.fit_bounds([[min(miny, result["shortest_geometry"].bounds[1]) - 0.01,
                   min(minx, result["shortest_geometry"].bounds[0]) - 0.01],
                  [max(maxy, result["shortest_geometry"].bounds[3]) + 0.01,
                   max(maxx, result["shortest_geometry"].bounds[2]) + 0.01]])
    render_map(m, 560)

    st.markdown(
        "**Legend:** solid dark blue = shortest route · dashed green = risk-aware "
        "route · faint red = higher-risk road segments near the route."
    )

with st.expander("Method & limitations"):
    st.markdown(
        """
- Two Dijkstra objectives: minimum **length**, and minimum **risk-weighted cost**
  `length × (1 + 5 × probability)`.
- Points snap to the nearest road node in the largest connected component; snap
  distance is reported. Unreachable pairs (e.g. across one-way constraints) return
  `no_path`.
- Place search uses OpenStreetMap Nominatim (internet required). If a place is not
  found, use the **Enter coordinates** option.
- **Research prototype** — not live navigation, no live traffic/closures, and no
  real emergency travel-time estimate.
"""
    )