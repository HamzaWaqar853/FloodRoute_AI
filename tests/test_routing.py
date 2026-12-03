"""Routing graph and route comparison tests."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_graphml_exists(processed):
    assert (processed / "karachi_road_network.graphml").exists()


def test_routing_assets_load():
    from src.route_optimization import load_routing_assets

    assets = load_routing_assets()
    assert assets["node_count"] > 1000
    assert assets["largest_component_nodes"] > 1000


def test_route_comparison_ok():
    from src.route_optimization import SCENARIOS, compare_coordinates, load_routing_assets

    assets = load_routing_assets()
    scenario = next(s for s in SCENARIOS if s["id"] == "gulshan_to_clifton")
    result = compare_coordinates(
        assets,
        scenario["origin_lat"], scenario["origin_lon"],
        scenario["destination_lat"], scenario["destination_lon"],
    )
    assert result["status"] == "ok"
    # Risk-aware path is never shorter than the shortest path.
    assert result["risk_weighted"]["length_m"] + 0.05 >= result["shortest"]["length_m"]
    assert result["risk_weighted"]["risk_weighted_cost_m"] <= result["shortest"]["risk_weighted_cost_m"] + 0.05