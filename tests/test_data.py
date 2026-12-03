"""Dataset loading, CRS, and raster alignment tests."""

import numpy as np
import rasterio


def test_rasters_exist(processed):
    for name in [
        "karachi_aligned_features_100m.tif",
        "karachi_flood_event_labels_100m.tif",
        "karachi_flood_probability_2022.tif",
        "karachi_relative_flood_risk_2022.tif",
    ]:
        assert (processed / name).exists(), name


def test_crs_and_alignment(processed):
    with rasterio.open(processed / "karachi_aligned_features_100m.tif") as src:
        crs = src.crs
        shape = (src.height, src.width)
        transform = src.transform
    with rasterio.open(processed / "karachi_flood_event_labels_100m.tif") as src:
        assert src.crs == crs
        assert (src.height, src.width) == shape
        assert src.transform == transform
    assert crs.to_string() == "EPSG:32642"


def test_probability_values_in_range(processed):
    with rasterio.open(processed / "karachi_flood_probability_2022.tif") as src:
        data = src.read(1)
        nodata = src.nodata
    valid = data != nodata
    assert valid.any()
    vals = data[valid]
    assert vals.min() >= 0.0
    assert vals.max() <= 1.0


def test_labels_are_event_classes(processed):
    with rasterio.open(processed / "karachi_flood_event_labels_100m.tif") as src:
        data = src.read(1)
    unique = set(np.unique(data).tolist())
    assert unique.issubset({0, 1, 255})
    assert 1 in unique and 0 in unique