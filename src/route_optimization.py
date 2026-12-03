"""Emergency route comparison on the existing Karachi road graph.

Two objectives are solved with Dijkstra's algorithm:

- shortest path, minimizing edge length in metres
- risk-weighted path, minimizing the stored heuristic
  length * (1 + 5 * mean flood probability)

The risk-weighted cost is the penalty already written to the road graph.
It is not travel time, fuel use, or a measure of live flood conditions.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.ops import transform as shapely_transform

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "processed" / "karachi_road_network.graphml"
BOUNDARY = ROOT / "data" / "processed" / "karachi_division_clean.geojson"
ASSETS = ROOT / "data" / "processed" / "routing_assets.joblib"
ROUTE_DIR = ROOT / "outputs" / "routes"
MAP_DIR = ROOT / "outputs" / "maps"
REPORT_DIR = ROOT / "reports"

HIGH_PROBABILITY = 0.2391
MAX_SNAP_METRES = 15000.0

TO_PROJECTED = Transformer.from_crs("EPSG:4326", "EPSG:32642", always_xy=True)
TO_WGS84 = Transformer.from_crs("EPSG:32642", "EPSG:4326", always_xy=True)

NS = "{http://graphml.graphdrawing.org/xmlns}"
NODE_TAG = f"{NS}node"
EDGE_TAG = f"{NS}edge"
DATA_TAG = f"{NS}data"

# Stored GraphML attribute keys from road_flood_exposure.py.
KEY_X = "d0"
KEY_Y = "d1"
KEY_LENGTH = "d2"
KEY_PROBABILITY = "d3"
KEY_COST = "d4"

SCENARIOS = [
    {
        "id": "airport_to_keamari",
        "origin_name": "Jinnah International Airport",
        "destination_name": "Keamari",
        "origin_lat": 24.9008,
        "origin_lon": 67.1681,
        "destination_lat": 24.8160,
        "destination_lon": 66.9750,
    },
    {
        "id": "north_nazimabad_to_korangi",
        "origin_name": "North Nazimabad",
        "destination_name": "Korangi",
        "origin_lat": 24.9340,
        "origin_lon": 67.0360,
        "destination_lat": 24.8340,
        "destination_lon": 67.1400,
    },
    {
        "id": "gulshan_to_clifton",
        "origin_name": "Gulshan-e-Iqbal",
        "destination_name": "Clifton",
        "origin_lat": 24.9200,
        "origin_lon": 67.0920,
        "destination_lat": 24.8130,
        "destination_lon": 67.0300,
    },
    {
        "id": "saddar_to_malir",
        "origin_name": "Saddar",
        "destination_name": "Malir",
        "origin_lat": 24.8600,
        "origin_lon": 67.0270,
        "destination_lat": 24.8940,
        "destination_lon": 67.1950,
    },
]


def _data_map(element) -> dict[str, str]:
    values = {}
    for child in element:
        if child.tag == DATA_TAG and child.text is not None:
            values[child.get("key")] = child.text
    return values


def _release(element) -> None:
    parent = element.getparent()
    element.clear()
    if parent is not None:
        parent.remove(element)


def parse_graphml(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream the GraphML file into node coordinates and edge arrays."""
    xs: list[float] = []
    ys: list[float] = []
    index: dict[str, int] = {}
    sources: list[int] = []
    targets: list[int] = []
    lengths: list[float] = []
    probabilities: list[float] = []
    costs: list[float] = []

    for _, element in etree.iterparse(
        path, events=("end",), tag=(NODE_TAG, EDGE_TAG), huge_tree=True
    ):
        if element.tag == NODE_TAG:
            values = _data_map(element)
            node_id = element.get("id")
            if node_id is not None and KEY_X in values and KEY_Y in values:
                index[node_id] = len(xs)
                xs.append(float(values[KEY_X]))
                ys.append(float(values[KEY_Y]))
                if len(xs) % 50000 == 0:
                    print(f"  nodes read: {len(xs):,}", flush=True)
            _release(element)
            continue

        values = _data_map(element)
        source = index.get(element.get("source"))
        target = index.get(element.get("target"))
        if (
            source is not None
            and target is not None
            and KEY_LENGTH in values
            and KEY_PROBABILITY in values
            and KEY_COST in values
        ):
            length = float(values[KEY_LENGTH])
            probability = float(values[KEY_PROBABILITY])
            cost = float(values[KEY_COST])
            if (
                np.isfinite(length)
                and np.isfinite(probability)
                and np.isfinite(cost)
                and length > 0
                and cost > 0
                and 0 <= probability <= 1
            ):
                sources.append(source)
                targets.append(target)
                lengths.append(length)
                probabilities.append(probability)
                costs.append(cost)
                if len(sources) % 100000 == 0:
                    print(f"  edges read: {len(sources):,}", flush=True)
        _release(element)

    xy = np.column_stack([np.asarray(xs), np.asarray(ys)])
    return (
        xy,
        np.asarray(sources, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
        np.asarray(lengths, dtype=np.float64),
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(costs, dtype=np.float64),
    )


def _minimum_parallel_edges(
    sources: np.ndarray,
    targets: np.ndarray,
    lengths: np.ndarray,
    probabilities: np.ndarray,
    costs: np.ndarray,
    objective: str,
) -> dict[tuple[int, int], tuple[float, float, float]]:
    """Keep one directed edge per node pair: the minimum of `objective`."""
    order_values = lengths if objective == "length" else costs
    order = np.argsort(order_values, kind="mergesort")
    chosen: dict[tuple[int, int], tuple[float, float, float]] = {}
    for position in order:
        key = (int(sources[position]), int(targets[position]))
        if key in chosen:
            continue
        chosen[key] = (
            float(lengths[position]),
            float(probabilities[position]),
            float(costs[position]),
        )
    return chosen


def _csr_from_lookup(
    lookup: dict[tuple[int, int], tuple[float, float, float]],
    node_count: int,
    value_index: int,
) -> csr_matrix:
    if not lookup:
        raise RuntimeError("Road graph contains no usable edges.")
    pairs = np.asarray(list(lookup.keys()), dtype=np.int32)
    values = np.asarray([item[value_index] for item in lookup.values()], dtype=np.float64)
    return csr_matrix(
        (values, (pairs[:, 0], pairs[:, 1])),
        shape=(node_count, node_count),
    )


def build_routing_assets(graphml_path: Path = GRAPHML) -> dict:
    print("Reading road graph:", graphml_path)
    xy, sources, targets, lengths, probabilities, costs = parse_graphml(graphml_path)
    print(f"Nodes: {len(xy):,}")
    print(f"Directed edges kept: {len(sources):,}")

    length_edges = _minimum_parallel_edges(
        sources, targets, lengths, probabilities, costs, "length"
    )
    risk_edges = _minimum_parallel_edges(
        sources, targets, lengths, probabilities, costs, "cost"
    )
    node_count = int(len(xy))
    length_graph = _csr_from_lookup(length_edges, node_count, 0)
    risk_graph = _csr_from_lookup(risk_edges, node_count, 2)

    component_count, labels = connected_components(
        length_graph, directed=True, connection="weak"
    )
    largest_label = int(np.bincount(labels).argmax())
    component_nodes = np.flatnonzero(labels == largest_label).astype(np.int32)

    assets = {
        "xy": xy,
        "component_nodes": component_nodes,
        "length_graph": length_graph,
        "risk_graph": risk_graph,
        "length_edges": length_edges,
        "risk_edges": risk_edges,
        "node_count": node_count,
        "raw_edge_count": int(len(sources)),
        "component_count": int(component_count),
        "largest_component_nodes": int(len(component_nodes)),
        "graphml": str(graphml_path),
    }
    return assets


def load_routing_assets(rebuild: bool = False) -> dict:
    stale = (
        rebuild
        or not ASSETS.exists()
        or ASSETS.stat().st_mtime < GRAPHML.stat().st_mtime
    )
    if not stale:
        assets = joblib.load(ASSETS)
    else:
        assets = build_routing_assets()
        ASSETS.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(assets, ASSETS, compress=3)
        print("Cached routing assets:", ASSETS)

    assets["tree"] = cKDTree(assets["xy"][assets["component_nodes"]])
    return assets


def snap_to_network(
    assets: dict, latitude: float, longitude: float
) -> tuple[int, float]:
    x, y = TO_PROJECTED.transform(longitude, latitude)
    distance, local_index = assets["tree"].query([x, y])
    node = int(assets["component_nodes"][int(local_index)])
    return node, float(distance)


def reconstruct_path(predecessors: np.ndarray, source: int, target: int) -> list[int] | None:
    if source == target:
        return [source]
    path = [int(target)]
    seen = {int(target)}
    while path[-1] != source:
        previous = int(predecessors[path[-1]])
        if previous < 0 or previous in seen:
            return None
        seen.add(previous)
        path.append(previous)
        if len(path) > predecessors.shape[0]:
            return None
    path.reverse()
    return path


def summarize_path(
    path: list[int],
    lookup: dict[tuple[int, int], tuple[float, float, float]],
) -> dict | None:
    length = 0.0
    cost = 0.0
    weighted_probability = 0.0
    high_length = 0.0
    for start, end in zip(path[:-1], path[1:]):
        record = lookup.get((start, end))
        if record is None:
            return None
        edge_length, probability, edge_cost = record
        length += edge_length
        cost += edge_cost
        weighted_probability += probability * edge_length
        if probability >= HIGH_PROBABILITY:
            high_length += edge_length
    return {
        "nodes": len(path),
        "edges": len(path) - 1,
        "length_m": length,
        "risk_weighted_cost_m": cost,
        "length_weighted_mean_probability": (
            weighted_probability / length if length else None
        ),
        "high_risk_length_m": high_length,
        "high_risk_length_share": high_length / length if length else None,
    }


def _route(
    assets: dict,
    source: int,
    target: int,
    graph_key: str,
    lookup_key: str,
) -> tuple[list[int] | None, dict | None, float]:
    distances, predecessors = dijkstra(
        assets[graph_key],
        directed=True,
        indices=source,
        return_predecessors=True,
    )
    distance = float(distances[target])
    if not np.isfinite(distance):
        return None, None, distance
    path = reconstruct_path(predecessors, source, target)
    if path is None:
        return None, None, distance
    summary = summarize_path(path, assets[lookup_key])
    return path, summary, distance


def path_linestring(assets: dict, path: list[int]):
    coordinates = assets["xy"][path]
    projected = LineString(coordinates)
    return shapely_transform(TO_WGS84.transform, projected)


def compare_coordinates(
    assets: dict,
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
    origin_name: str = "Origin",
    destination_name: str = "Destination",
    scenario_id: str = "custom",
) -> dict:
    """Compare shortest and risk-weighted routes between two WGS84 points."""
    origin_node, origin_snap = snap_to_network(assets, origin_lat, origin_lon)
    destination_node, destination_snap = snap_to_network(
        assets, destination_lat, destination_lon
    )
    result = {
        "id": scenario_id,
        "origin_name": origin_name,
        "destination_name": destination_name,
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "destination_lat": destination_lat,
        "destination_lon": destination_lon,
        "origin_snap_m": origin_snap,
        "destination_snap_m": destination_snap,
        "status": "ok",
        "message": "",
    }

    if origin_snap > MAX_SNAP_METRES or destination_snap > MAX_SNAP_METRES:
        result["status"] = "snap_too_far"
        result["message"] = (
            "A requested point is more than "
            f"{MAX_SNAP_METRES:.0f} m from the largest connected road component."
        )
        return result

    if origin_node == destination_node:
        result["status"] = "same_node"
        result["message"] = "Both points snap to the same road node."
        return result

    shortest_path, shortest, shortest_distance = _route(
        assets, origin_node, destination_node, "length_graph", "length_edges"
    )
    risk_path, risk, risk_distance = _route(
        assets, origin_node, destination_node, "risk_graph", "risk_edges"
    )

    if shortest is None or risk is None or shortest_path is None or risk_path is None:
        result["status"] = "no_path"
        result["message"] = (
            "No directed path connects the snapped points in the stored road graph."
        )
        return result

    if abs(shortest["length_m"] - shortest_distance) > 0.05:
        raise RuntimeError("Shortest-path length does not match Dijkstra distance.")
    if abs(risk["risk_weighted_cost_m"] - risk_distance) > 0.05:
        raise RuntimeError("Risk-weighted cost does not match Dijkstra distance.")
    if shortest["length_m"] > risk["length_m"] + 0.05:
        raise RuntimeError("Shortest path is longer than the risk-weighted path.")
    if risk["risk_weighted_cost_m"] > shortest["risk_weighted_cost_m"] + 0.05:
        raise RuntimeError("Risk-weighted path has a higher risk-weighted cost.")

    result["shortest"] = shortest
    result["risk_weighted"] = risk
    result["shortest_geometry"] = path_linestring(assets, shortest_path)
    result["risk_geometry"] = path_linestring(assets, risk_path)
    result["origin_snapped"] = shapely_transform(
        TO_WGS84.transform, Point(assets["xy"][origin_node])
    )
    result["destination_snapped"] = shapely_transform(
        TO_WGS84.transform, Point(assets["xy"][destination_node])
    )
    result["length_difference_m"] = risk["length_m"] - shortest["length_m"]
    result["cost_difference_m"] = (
        shortest["risk_weighted_cost_m"] - risk["risk_weighted_cost_m"]
    )
    result["probability_difference"] = (
        shortest["length_weighted_mean_probability"]
        - risk["length_weighted_mean_probability"]
    )
    return result


def _jsonable(result: dict) -> dict:
    exported = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "shortest_geometry",
            "risk_geometry",
            "origin_snapped",
            "destination_snapped",
        }
    }
    if result.get("origin_snapped") is not None:
        exported["snapped_origin_lon"] = float(result["origin_snapped"].x)
        exported["snapped_origin_lat"] = float(result["origin_snapped"].y)
        exported["snapped_destination_lon"] = float(result["destination_snapped"].x)
        exported["snapped_destination_lat"] = float(result["destination_snapped"].y)
    return exported


def run_scenarios(assets: dict) -> list[dict]:
    results = []
    for scenario in SCENARIOS:
        print(
            "Routing:",
            scenario["origin_name"],
            "->",
            scenario["destination_name"],
        )
        results.append(
            compare_coordinates(
                assets,
                origin_lat=scenario["origin_lat"],
                origin_lon=scenario["origin_lon"],
                destination_lat=scenario["destination_lat"],
                destination_lon=scenario["destination_lon"],
                origin_name=scenario["origin_name"],
                destination_name=scenario["destination_name"],
                scenario_id=scenario["id"],
            )
        )
        print("  status:", results[-1]["status"])
    return results


def save_outputs(assets: dict, results: list[dict]) -> dict[str, Path]:
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    features = []
    for result in results:
        records.append(_jsonable(result))
        if result["status"] != "ok":
            continue
        for objective, geometry_key in (
            ("shortest", "shortest_geometry"),
            ("risk_weighted", "risk_geometry"),
        ):
            metrics = result[objective]
            features.append(
                {
                    "scenario_id": result["id"],
                    "origin": result["origin_name"],
                    "destination": result["destination_name"],
                    "objective": objective,
                    "length_m": metrics["length_m"],
                    "risk_weighted_cost_m": metrics["risk_weighted_cost_m"],
                    "length_weighted_mean_probability": metrics[
                        "length_weighted_mean_probability"
                    ],
                    "high_risk_length_share": metrics["high_risk_length_share"],
                    "geometry": result[geometry_key],
                }
            )

    json_path = ROUTE_DIR / "route_scenarios.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    table_rows = []
    for result in results:
        if result["status"] != "ok":
            table_rows.append(
                {
                    "scenario_id": result["id"],
                    "origin": result["origin_name"],
                    "destination": result["destination_name"],
                    "status": result["status"],
                    "message": result["message"],
                }
            )
            continue
        for objective in ("shortest", "risk_weighted"):
            metrics = result[objective]
            table_rows.append(
                {
                    "scenario_id": result["id"],
                    "origin": result["origin_name"],
                    "destination": result["destination_name"],
                    "status": "ok",
                    "objective": objective,
                    "length_m": metrics["length_m"],
                    "risk_weighted_cost_m": metrics["risk_weighted_cost_m"],
                    "length_weighted_mean_probability": metrics[
                        "length_weighted_mean_probability"
                    ],
                    "high_risk_length_m": metrics["high_risk_length_m"],
                    "high_risk_length_share": metrics["high_risk_length_share"],
                    "origin_snap_m": result["origin_snap_m"],
                    "destination_snap_m": result["destination_snap_m"],
                }
            )
    table = pd.DataFrame(table_rows)
    csv_path = REPORT_DIR / "route_optimization_comparison.csv"
    table.to_csv(csv_path, index=False)

    geojson_path = ROUTE_DIR / "route_scenarios.geojson"
    if features:
        gpd.GeoDataFrame(features, geometry="geometry", crs="EPSG:4326").to_file(
            geojson_path, driver="GeoJSON"
        )
    elif geojson_path.exists():
        geojson_path.unlink()

    map_path = MAP_DIR / "emergency_route_comparison.png"
    _write_map(results, map_path)
    report_path = REPORT_DIR / "route_optimization_report.txt"
    _write_report(assets, results, report_path)

    return {
        "json": json_path,
        "csv": csv_path,
        "geojson": geojson_path,
        "map": map_path,
        "report": report_path,
    }


def _write_map(results: list[dict], path: Path) -> None:
    boundary = gpd.read_file(BOUNDARY)
    fig, ax = plt.subplots(figsize=(11, 11))
    boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)

    colors = ["#1b4f72", "#196f3d", "#6c3483", "#b9770e"]
    plotted = False
    for result, color in zip(results, colors):
        if result["status"] != "ok":
            continue
        plotted = True
        label = f"{result['origin_name']} to {result['destination_name']}"
        gpd.GeoSeries([result["shortest_geometry"]], crs="EPSG:4326").plot(
            ax=ax, color=color, linewidth=1.6, label=f"{label} — shortest"
        )
        gpd.GeoSeries([result["risk_geometry"]], crs="EPSG:4326").plot(
            ax=ax, color=color, linewidth=1.6, linestyle="--", label=f"{label} — risk-weighted"
        )

    ax.set_title("Karachi emergency route comparison")
    ax.set_axis_off()
    if plotted:
        ax.legend(loc="best", fontsize=7)
    else:
        ax.text(0.5, 0.5, "No connected route was found", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_report(assets: dict, results: list[dict], path: Path) -> None:
    lines = [
        "FLOODROUTE AI - EMERGENCY ROUTE OPTIMIZATION",
        "=" * 55,
        "",
        "Graph source: data/processed/karachi_road_network.graphml",
        f"Graph nodes: {assets['node_count']}",
        f"Directed edges used: {assets['raw_edge_count']}",
        f"Weakly connected components: {assets['component_count']}",
        f"Largest component nodes: {assets['largest_component_nodes']}",
        "",
        "Objectives:",
        "- shortest: minimize road length (metres)",
        "- risk_weighted: minimize stored cost length * (1 + 5 * probability)",
        "",
        "High-risk length uses mean segment probability >= 0.2391,",
        "the same threshold as the existing road exposure classification.",
        "",
        "Requested points are snapped to the nearest node in the largest",
        "weakly connected component. Snap distance is reported for each point.",
        "",
        "This is not a live navigation service. Flood probabilities are",
        "2022 event-label model estimates. The risk cost is a distance",
        "penalty, not travel time or observed inundation depth.",
        "",
    ]
    for result in results:
        lines.append(
            f"{result['origin_name']} -> {result['destination_name']}"
        )
        lines.append(f"Status: {result['status']}")
        if result["status"] != "ok":
            lines.append(result["message"])
            lines.append("")
            continue
        lines.append(
            f"Snap distance (m): origin {result['origin_snap_m']:.1f}, "
            f"destination {result['destination_snap_m']:.1f}"
        )
        for name in ("shortest", "risk_weighted"):
            metrics = result[name]
            lines.append(
                f"{name}: length {metrics['length_m']:.1f} m; "
                f"risk-weighted cost {metrics['risk_weighted_cost_m']:.1f}; "
                f"length-weighted mean probability "
                f"{metrics['length_weighted_mean_probability']:.4f}; "
                f"high-risk length share {metrics['high_risk_length_share']:.4f}"
            )
        lines.append(
            f"Extra length on risk-weighted path: {result['length_difference_m']:.1f} m"
        )
        lines.append(
            "Shortest minus risk-weighted mean probability: "
            f"{result['probability_difference']:.4f}"
        )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    assets = load_routing_assets()
    results = run_scenarios(assets)
    outputs = save_outputs(assets, results)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
