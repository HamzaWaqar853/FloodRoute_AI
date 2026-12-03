
import json
import math
from pathlib import Path
from collections import Counter

import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
import matplotlib.pyplot as plt

from pyproj import Transformer
from shapely.geometry import LineString, mapping
from shapely.ops import unary_union


# =========================================================
# FLOODROUTE AI - ROAD FLOOD EXPOSURE ANALYSIS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = ROOT / "cache"
BOUNDARY_FILE = ROOT / "data/processed/karachi_division_clean.geojson"
PROBABILITY_FILE = ROOT / "data/processed/karachi_flood_probability_2022.tif"

OUTPUT_DIR = ROOT / "outputs/maps"
PROCESSED_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:32642"

print("=" * 65)
print("FLOODROUTE AI - ROAD FLOOD EXPOSURE ANALYSIS")
print("=" * 65)


# =========================================================
# 1. LOAD KARACHI BOUNDARY
# =========================================================

print("\n[1/6] Loading Karachi boundary...")

boundary_gdf = gpd.read_file(BOUNDARY_FILE).to_crs(TARGET_CRS)
study_area = unary_union(boundary_gdf.geometry)


# =========================================================
# 2. READ OSM CACHE
# =========================================================

print("\n[2/6] Reading cached OpenStreetMap data...")

cache_files = list(CACHE_DIR.glob("*.json"))

if not cache_files:
    raise FileNotFoundError("No JSON files found in cache folder.")

nodes = {}
ways = {}

for file in cache_files:
    print("Reading:", file.name)

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for element in data.get("elements", []):

        if element.get("type") == "node":
            if "lat" in element and "lon" in element:
                nodes[element["id"]] = (
                    element["lon"],
                    element["lat"]
                )

        elif element.get("type") == "way":
            tags = element.get("tags", {})

            if tags.get("highway"):
                ways[element["id"]] = element

print("Unique nodes:", len(nodes))
print("Unique road ways:", len(ways))

if not ways:
    raise RuntimeError("No road ways found in cached data.")


# =========================================================
# 3. CONVERT ROAD SEGMENTS AND SAMPLE FLOOD PROBABILITY
# =========================================================

print("\n[3/6] Building road segments and sampling flood probability...")

transformer = Transformer.from_crs(
    "EPSG:4326",
    TARGET_CRS,
    always_xy=True
)

road_records = []
G = nx.MultiDiGraph()

missing_nodes = 0
outside_segments = 0
no_probability = 0
valid_segments = 0

risk_counts = Counter()

with rasterio.open(PROBABILITY_FILE) as src:

    raster_nodata = src.nodata

    def sample_probability(geometry):

        if geometry.geom_type == "LineString":
            lines = [geometry]
        elif geometry.geom_type == "MultiLineString":
            lines = list(geometry.geoms)
        else:
            return None

        values = []

        for line in lines:
            count = max(2, int(math.ceil(line.length / 100)) + 1)

            for i in range(count):
                point = line.interpolate(i / (count - 1), normalized=True)

                value = next(src.sample([(point.x, point.y)]))[0]

                if (
                    np.isfinite(value)
                    and (raster_nodata is None or value != raster_nodata)
                    and 0 <= value <= 1
                ):
                    values.append(float(value))

        if not values:
            return None

        return float(np.mean(values))

    for way_id, way in ways.items():

        refs = way.get("nodes", [])

        tags = way.get("tags", {})
        highway = tags.get("highway", "unknown")
        road_name = tags.get("name", "Unnamed road")

        oneway = tags.get("oneway", "no")

        for i in range(len(refs) - 1):

            node_a = refs[i]
            node_b = refs[i + 1]

            if node_a not in nodes or node_b not in nodes:
                missing_nodes += 1
                continue

            lon1, lat1 = nodes[node_a]
            lon2, lat2 = nodes[node_b]

            x1, y1 = transformer.transform(lon1, lat1)
            x2, y2 = transformer.transform(lon2, lat2)

            line = LineString([(x1, y1), (x2, y2)])

            if line.length == 0:
                continue

            clipped = line.intersection(study_area)

            if clipped.is_empty:
                outside_segments += 1
                continue

            if clipped.geom_type not in ("LineString", "MultiLineString"):
                continue

            mean_probability = sample_probability(clipped)

            if mean_probability is None:
                no_probability += 1
                continue

            if mean_probability >= 0.2391:
                risk_class = "High"
            elif mean_probability >= 0.1535:
                risk_class = "Medium"
            elif mean_probability >= 0.079:
                risk_class = "Low"
            else:
                risk_class = "Very Low"

            risk_counts[risk_class] += 1

            length_m = float(line.length)

            risk_cost = length_m * (1 + 5 * mean_probability)

            road_records.append({
                "osm_id": str(way_id),
                "segment": int(i),
                "highway": highway,
                "name": road_name,
                "length_m": length_m,
                "mean_probability": mean_probability,
                "risk_class": risk_class,
                "risk_cost_m": risk_cost,
                "oneway": oneway,
                "geometry": clipped
            })

            valid_segments += 1

            # Add nodes for route network
            G.add_node(
                node_a,
                x=float(x1),
                y=float(y1)
            )

            G.add_node(
                node_b,
                x=float(x2),
                y=float(y2)
            )

            edge_attributes = {
                "length": length_m,
                "mean_flood_probability": mean_probability,
                "risk_weighted_cost_m": risk_cost,
                "highway": highway,
                "name": road_name,
                "geometry_wkt": line.wkt
            }

            # Direction handling
            if oneway == "-1":
                G.add_edge(
                    node_b,
                    node_a,
                    key=f"{way_id}_{i}",
                    **edge_attributes
                )

            else:
                G.add_edge(
                    node_a,
                    node_b,
                    key=f"{way_id}_{i}",
                    **edge_attributes
                )

                if oneway not in ("yes", "1", "true"):
                    G.add_edge(
                        node_b,
                        node_a,
                        key=f"{way_id}_{i}_reverse",
                        **edge_attributes
                    )


# =========================================================
# 4. CREATE ROAD EXPOSURE DATA
# =========================================================

print("\n[4/6] Creating road exposure dataset...")

if not road_records:
    raise RuntimeError(
        "No valid road segments found. Check cache node coverage "
        "and raster alignment."
    )

roads_gdf = gpd.GeoDataFrame(
    road_records,
    geometry="geometry",
    crs=TARGET_CRS
)

gpkg_path = PROCESSED_DIR / "karachi_road_flood_exposure.gpkg"

roads_gdf.to_file(
    gpkg_path,
    layer="road_exposure",
    driver="GPKG"
)

graph_path = PROCESSED_DIR / "karachi_road_network.graphml"

nx.write_graphml(G, graph_path)

print("Road segments:", len(roads_gdf))
print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())


# =========================================================
# 5. CREATE ROAD EXPOSURE MAP
# =========================================================

print("\n[5/6] Creating road flood exposure map...")

fig, ax = plt.subplots(figsize=(12, 12))

boundary_gdf.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

colors = {
    "Very Low": "#2ca25f",
    "Low": "#fee08b",
    "Medium": "#f46d43",
    "High": "#d73027"
}

for risk_class, color in colors.items():

    subset = roads_gdf[roads_gdf["risk_class"] == risk_class]

    if not subset.empty:
        subset.plot(
            ax=ax,
            color=color,
            linewidth=0.55,
            label=risk_class
        )

ax.set_title(
    "Karachi Road Network - Flood Exposure (2022 Model)",
    fontsize=14
)

ax.set_axis_off()
ax.legend(title="Relative Flood Risk")

map_path = OUTPUT_DIR / "karachi_road_flood_exposure.png"

plt.savefig(
    map_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 6. SAVE REPORT
# =========================================================

print("\n[6/6] Saving report...")

report_path = REPORT_DIR / "road_flood_exposure_report.txt"

with open(report_path, "w", encoding="utf-8") as f:

    f.write("FLOODROUTE AI - ROAD FLOOD EXPOSURE REPORT\n")
    f.write("=" * 55 + "\n\n")

    f.write(f"Cached road ways: {len(ways)}\n")
    f.write(f"Available OSM nodes: {len(nodes)}\n")
    f.write(f"Valid road segments: {valid_segments}\n")
    f.write(f"Missing-node segments: {missing_nodes}\n")
    f.write(f"Outside-boundary segments: {outside_segments}\n")
    f.write(f"No-valid-probability segments: {no_probability}\n\n")

    f.write("Risk category counts:\n")

    for category in ["Very Low", "Low", "Medium", "High"]:
        f.write(f"{category}: {risk_counts[category]}\n")

    f.write("\nImportant limitations:\n")
    f.write(
        "Flood probabilities represent model estimates associated "
        "with 2022 event labels, not future flood forecasts.\n"
    )

    f.write(
        "Risk-weighted cost is a heuristic distance penalty, "
        "not actual travel time or live traffic.\n"
    )

print("\n" + "=" * 65)
print("ROAD FLOOD EXPOSURE ANALYSIS COMPLETED")
print("=" * 65)

print("GeoPackage:", gpkg_path)
print("GraphML:", graph_path)
print("Map:", map_path)
print("Report:", report_path)
