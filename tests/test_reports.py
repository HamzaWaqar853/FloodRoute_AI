"""Report, map, and dashboard module presence tests."""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))


def test_key_reports_exist(root):
    for name in [
        "ml_model_comparison.csv",
        "ml_classification_reports.txt",
        "feature_importance.csv",
        "permutation_importance.csv",
        "shap_feature_importance.csv",
        "road_flood_exposure_report.txt",
        "route_optimization_report.txt",
        "flood_probability_mapping_report.txt",
        "explainable_ai_report.txt",
    ]:
        assert (root / "reports" / name).exists(), name


def test_key_maps_exist(root):
    for name in [
        "karachi_flood_probability_map.png",
        "karachi_relative_flood_risk_map.png",
        "karachi_road_flood_exposure.png",
        "emergency_route_comparison.png",
    ]:
        assert (root / "outputs" / "maps" / name).exists(), name


def test_dashboard_modules_import():
    for module in ["utils.data_access", "components.ui"]:
        importlib.import_module(module)


def test_home_and_pages_exist(root):
    assert (root / "app" / "Home.py").exists()
    pages = list((root / "app" / "pages").glob("*.py"))
    assert len(pages) >= 6