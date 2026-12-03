"""Shared data access and styling helpers for the FloodRoute AI dashboard.

All heavy loading is cached with Streamlit's cache so that page switches do
not re-read large rasters or the road GeoPackage. Every map in the dashboard
is generated from the real project outputs; nothing is a decorative image
masquerading as an interactive layer.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from matplotlib import colormaps
from rasterio.warp import reproject, transform_bounds
from rasterio.transform import from_bounds

ROOT = Path(__file__).resolve().parent.parent.parent

import sys as _sys

if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MAPS = ROOT / "outputs" / "maps"
GRAPHS = ROOT / "outputs" / "graphs"
ROUTES = ROOT / "outputs" / "routes"

PROBABILITY_TIF = PROCESSED / "karachi_flood_probability_2022.tif"
RISK_TIF = PROCESSED / "karachi_relative_flood_risk_2022.tif"
LABELS_TIF = PROCESSED / "karachi_flood_event_labels_100m.tif"
BOUNDARY = PROCESSED / "karachi_division_clean.geojson"
ROADS_GPKG = PROCESSED / "karachi_road_flood_exposure.gpkg"

RISK_COLORS = {
    "Very Low": "#2ca25f",
    "Low": "#fee08b",
    "Medium": "#f46d43",
    "High": "#d73027",
}

PROJECTED_CRS = "EPSG:32642"


@st.cache_data(show_spinner="Loading Karachi boundary...")
def load_boundary() -> dict:
    gdf = gpd.read_file(BOUNDARY).to_crs("EPSG:4326")
    return gdf.__geo_interface__


@st.cache_data(show_spinner="Preparing flood probability overlay...")
def load_probability_overlay() -> tuple[np.ndarray, list[list[float]]]:
    return _raster_overlay(PROBABILITY_TIF, kind="probability")


@st.cache_data(show_spinner="Preparing relative-risk overlay...")
def load_risk_overlay() -> tuple[np.ndarray, list[list[float]]]:
    return _raster_overlay(RISK_TIF, kind="risk")


@st.cache_data(show_spinner="Preparing historical label overlay...")
def load_labels_overlay() -> tuple[np.ndarray, list[list[float]]]:
    return _raster_overlay(LABELS_TIF, kind="labels")


def _raster_overlay(path: Path, kind: str, out_width: int = 1100):
    with rasterio.open(path) as src:
        src_crs = src.crs
        left, bottom, right, top = src.bounds
        west, south, east, north = transform_bounds(src_crs, "EPSG:4326", left, bottom, right, top)
        out_height = max(1, int(out_width * (north - south) / (east - west)))
        transform = from_bounds(west, south, east, north, out_width, out_height)

        source = src.read(1).astype(np.float32)
        nodata = src.nodata
        destination = np.full((out_height, out_width), np.nan, dtype=np.float32)

        reproject(
            source,
            destination,
            src_transform=src.transform,
            src_crs=src_crs,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            src_nodata=nodata,
            dst_nodata=np.nan,
            resampling=rasterio.enums.Resampling.nearest,
        )

    rgba = np.zeros((out_height, out_width, 4), dtype=np.uint8)

    if kind == "probability":
        cmap = colormaps["YlOrRd"]
        normed = np.clip(destination, 0, 1)
        colors = (cmap(normed) * 255).astype(np.uint8)
        rgba[..., :3] = colors[..., :3]
        rgba[..., 3] = np.where(np.isfinite(destination), 235, 0)
    elif kind == "risk":
        palette = {1: (47, 161, 95), 2: (254, 224, 139), 3: (244, 109, 67), 4: (215, 48, 39)}
        for value, (r, g, b) in palette.items():
            mask = destination == value
            rgba[mask] = [r, g, b, 210]
    elif kind == "labels":
        rgba[destination == 0] = [110, 170, 220, 120]
        rgba[destination == 1] = [215, 48, 39, 235]

    bounds = [[south, west], [north, east]]
    return rgba, bounds


@st.cache_data(show_spinner="Loading road flood exposure (GeoPackage)...")
def load_roads() -> gpd.GeoDataFrame:
    gdf = gpd.read_file(ROADS_GPKG, layer="road_exposure").to_crs("EPSG:4326")
    return gdf


def roads_for_pydeck(gdf: gpd.GeoDataFrame, max_segments: int = 60000):
    """Return path coordinates and RGB colors for a pydeck PathLayer.

    The full GeoPackage always holds every segment; the interactive layer is
    capped for browser performance and the cap is reported in the UI.
    """
    if len(gdf) > max_segments:
        gdf = gdf.sample(max_segments, random_state=42)
    paths = []
    colors = []
    for geom, risk in zip(gdf.geometry, gdf["risk_class"]):
        if geom is None or geom.is_empty:
            continue
        color = _hex_to_rgb(RISK_COLORS.get(risk, "#999999"))
        if geom.geom_type == "LineString":
            parts = [geom]
        elif geom.geom_type == "MultiLineString":
            parts = list(geom.geoms)
        else:
            continue
        for part in parts:
            if part.is_empty:
                continue
            paths.append(list(part.coords))
            colors.append(color)
    return paths, colors


def _hex_to_rgb(value: str) -> list[int]:
    value = value.lstrip("#")
    return [int(value[i : i + 2], 16) for i in (0, 2, 4)]


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "ml_model_comparison.csv")


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "feature_importance.csv")


@st.cache_data
def load_permutation_importance() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "permutation_importance.csv")


@st.cache_data
def load_shap_importance() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "shap_feature_importance.csv")


@st.cache_data
def load_route_json() -> list[dict]:
    import json

    return json.loads((ROUTES / "route_scenarios.json").read_text(encoding="utf-8"))


@st.cache_data
def load_route_geojson() -> dict:
    import json

    return json.loads((ROUTES / "route_scenarios.geojson").read_text(encoding="utf-8"))


@st.cache_data
def load_route_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "route_optimization_comparison.csv")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else "Report not available."


@st.cache_data(show_spinner=False)
def geocode(place: str):
    """Geocode a place name to (lat, lon) via OpenStreetMap Nominatim."""
    import json
    import urllib.parse
    import urllib.request

    if not place or not place.strip():
        return None
    query = urllib.parse.urlencode({"q": place, "format": "json", "limit": 1})
    url = "https://nominatim.openstreetmap.org/search?" + query
    request = urllib.request.Request(url, headers={"User-Agent": "FloodRouteAI/1.0 (research)"})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"])
    except Exception:
        return None
    return None


def image_path(name: str) -> Path | None:
    for folder in (MAPS, GRAPHS):
        candidate = folder / name
        if candidate.exists():
            return candidate
    return None