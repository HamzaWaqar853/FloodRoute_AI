"""Summaries computed from existing FloodRoute AI outputs.

Reads the flood-probability raster and the road exposure GeoPackage.
Does not retrain models or overwrite those source files.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

ROOT = Path(__file__).resolve().parent.parent
PROBABILITY = ROOT / "data" / "processed" / "karachi_flood_probability_2022.tif"
DISTRICTS = ROOT / "data" / "processed" / "karachi_districts_clean.geojson"
ROADS = ROOT / "data" / "processed" / "karachi_road_flood_exposure.gpkg"
REPORTS = ROOT / "reports"

# Same cut points as src/road_flood_exposure.py (approximate map quartiles).
VERY_LOW_MAX = 0.079
LOW_MAX = 0.1535
MEDIUM_MAX = 0.2391


def road_exposure_summary() -> pd.DataFrame:
    """Aggregate stored road segments by the risk class already on each row."""
    with sqlite3.connect(ROADS) as con:
        frame = pd.read_sql_query(
            """
            SELECT
                risk_class,
                COUNT(*) AS segments,
                SUM(length_m) AS length_m,
                AVG(mean_probability) AS mean_probability,
                AVG(risk_cost_m) AS mean_risk_cost_m
            FROM road_exposure
            GROUP BY risk_class
            """,
            con,
        )
    order = {"Very Low": 0, "Low": 1, "Medium": 2, "High": 3}
    frame["sort"] = frame["risk_class"].map(order)
    frame = frame.sort_values("sort").drop(columns="sort")
    total_length = float(frame["length_m"].sum())
    frame["length_share"] = frame["length_m"] / total_length
    return frame


def district_probability_summary() -> pd.DataFrame:
    """Zonal statistics of the existing 2022 probability raster."""
    districts = gpd.read_file(DISTRICTS)
    rows = []

    with rasterio.open(PROBABILITY) as src:
        projected = districts.to_crs(src.crs)
        for (_, source), (_, geom_row) in zip(districts.iterrows(), projected.iterrows()):
            geometry = geom_row.geometry
            if geometry is None or geometry.is_empty:
                continue

            data, _ = mask(
                src,
                [geometry.__geo_interface__],
                crop=True,
                filled=True,
            )
            values = data[0].astype("float64")
            valid = values[np.isfinite(values) & (values >= 0) & (values <= 1)]

            if valid.size == 0:
                mean = median = p90 = np.nan
                high_share = np.nan
            else:
                mean = float(np.mean(valid))
                median = float(np.median(valid))
                p90 = float(np.quantile(valid, 0.90))
                high_share = float(np.mean(valid >= MEDIUM_MAX))

            rows.append(
                {
                    "District": source["District"],
                    "Town_attribute": source["Town"],
                    "valid_pixels": int(valid.size),
                    "mean_probability": mean,
                    "median_probability": median,
                    "p90_probability": p90,
                    "share_at_or_above_0_2391": high_share,
                }
            )

    return pd.DataFrame(rows).sort_values("mean_probability", ascending=False)


def write_summaries() -> tuple[Path, Path]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    roads = road_exposure_summary()
    districts = district_probability_summary()
    road_path = REPORTS / "road_exposure_length_summary.csv"
    district_path = REPORTS / "district_probability_summary.csv"
    roads.to_csv(road_path, index=False)
    districts.to_csv(district_path, index=False)
    return road_path, district_path


if __name__ == "__main__":
    road_path, district_path = write_summaries()
    print("Road summary:", road_path)
    print(pd.read_csv(road_path).to_string(index=False))
    print("District summary:", district_path)
    print(pd.read_csv(district_path).to_string(index=False))
