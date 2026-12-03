"""Road geometry and exposure tests."""

import geopandas as gpd


def test_road_gpkg_loads(processed):
    gdf = gpd.read_file(processed / "karachi_road_flood_exposure.gpkg", layer="road_exposure")
    assert len(gdf) > 1000
    for col in ["highway", "name", "length_m", "mean_probability", "risk_class", "geometry"]:
        assert col in gdf.columns, col


def test_risk_classes_valid(processed):
    gdf = gpd.read_file(processed / "karachi_road_flood_exposure.gpkg", layer="road_exposure")
    assert set(gdf["risk_class"].unique()).issubset({"Very Low", "Low", "Medium", "High"})


def test_probabilities_in_range(processed):
    gdf = gpd.read_file(processed / "karachi_road_flood_exposure.gpkg", layer="road_exposure")
    assert gdf["mean_probability"].between(0, 1).all()
    assert (gdf["length_m"] > 0).all()


def test_geometries_valid(processed):
    gdf = gpd.read_file(processed / "karachi_road_flood_exposure.gpkg", layer="road_exposure")
    assert gdf.geometry.is_valid.all()
    assert gdf.crs is not None