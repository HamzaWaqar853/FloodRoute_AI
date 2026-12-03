
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from shapely.geometry import mapping

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FLOOD_FILE = os.path.join(BASE, "data", "raw", "flood_frequency.tif")
FEATURE_FILE = os.path.join(
    BASE, "data", "processed", "karachi_aligned_features_100m.tif"
)
BOUNDARY_FILE = os.path.join(
    BASE, "data", "processed", "karachi_division_clean.geojson"
)

OUT_DIR = os.path.join(BASE, "data", "processed")
REPORT_DIR = os.path.join(BASE, "reports")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Frequency > 0 means at least one flood detection.
FLOOD_THRESHOLD = 0.0


def main():

    print("\n======================================")
    print("FLOODROUTE AI - FLOOD LABEL VALIDATION")
    print("======================================")

    for path in [FLOOD_FILE, FEATURE_FILE, BOUNDARY_FILE]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File missing: {path}")

    # Load target grid from aligned feature raster
    with rasterio.open(FEATURE_FILE) as features:
        profile = features.profile.copy()
        width = features.width
        height = features.height
        transform = features.transform
        target_crs = features.crs

    print("\nTarget grid:")
    print("CRS:", target_crs)
    print("Dimensions:", width, "x", height)

    # Load Karachi boundary
    boundary = gpd.read_file(BOUNDARY_FILE)

    if boundary.crs is None:
        raise ValueError("Boundary CRS is missing.")

    boundary = boundary.to_crs(target_crs)

    inside = geometry_mask(
        [mapping(g) for g in boundary.geometry],
        out_shape=(height, width),
        transform=transform,
        invert=True
    )

    # Read source flood frequency
    with rasterio.open(FLOOD_FILE) as src:

        print("\nSource flood raster:")
        print("CRS:", src.crs)
        print("Dimensions:", src.width, "x", src.height)
        print("NoData:", src.nodata)
        print("Bounds:", src.bounds)
        print("Band count:", src.count)

        if src.crs is None:
            raise ValueError("Flood raster CRS is missing.")

        source = src.read(1)

        print(
            "Source value range:",
            float(np.nanmin(source)),
            "to",
            float(np.nanmax(source))
        )

        frequency = np.full(
            (height, width),
            -9999.0,
            dtype=np.float32
        )

        reproject(
            source=rasterio.band(src, 1),
            destination=frequency,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=-9999.0,
            resampling=Resampling.average
        )

    # Restrict analysis to Karachi boundary
    valid = (
        inside
        & np.isfinite(frequency)
        & (frequency != -9999.0)
        & (frequency >= 0)
        & (frequency <= 100)
    )

    valid_count = int(valid.sum())
    boundary_count = int(inside.sum())

    print("\nSPATIAL COVERAGE")
    print("Boundary pixels:", boundary_count)
    print("Valid flood-label pixels:", valid_count)

    coverage = valid_count / max(boundary_count, 1) * 100
    print("Label coverage:", round(coverage, 2), "%")

    if valid_count == 0:
        raise RuntimeError(
            "Flood dataset has no valid overlap with Karachi Division. "
            "Do not train a model with this dataset."
        )

    values = frequency[valid]

    # Frequency distribution
    thresholds = [0, 1, 5, 10, 25, 50, 75]

    rows = []

    for threshold in thresholds:
        count = int(np.sum(values > threshold))

        rows.append({
            "Threshold_percent": threshold,
            "Flood_pixels_above_threshold": count,
            "Flood_pixel_percentage": round(
                count / valid_count * 100, 4
            )
        })

    report = pd.DataFrame(rows)

    print("\nFLOOD FREQUENCY DISTRIBUTION")
    print(report.to_string(index=False))

    print("\nFrequency statistics:")
    print("Minimum:", float(values.min()))
    print("Mean:", float(values.mean()))
    print("Median:", float(np.median(values)))
    print("Maximum:", float(values.max()))

    # Create provisional binary labels
    # 1 = at least one detection
    # 0 = valid observation, no detection
    labels = np.full(
        (height, width),
        255,
        dtype=np.uint8
    )

    labels[valid] = (
        frequency[valid] > FLOOD_THRESHOLD
    ).astype(np.uint8)

    no_flood = int(np.sum(labels[valid] == 0))
    flood = int(np.sum(labels[valid] == 1))

    print("\nPROVISIONAL CLASS BALANCE")
    print("No flood:", no_flood)
    print("Flood:", flood)

    print(
        "Flood percentage:",
        round(flood / valid_count * 100, 3), "%"
    )

    # Save aligned frequency raster
    output_profile = profile.copy()
    output_profile.update(
        count=1,
        dtype="float32",
        nodata=-9999.0,
        compress="lzw"
    )

    frequency_out = np.full(
        (height, width),
        -9999.0,
        dtype=np.float32
    )
    frequency_out[valid] = frequency[valid]

    frequency_path = os.path.join(
        OUT_DIR, "karachi_flood_frequency_100m.tif"
    )

    with rasterio.open(
        frequency_path, "w", **output_profile
    ) as dst:
        dst.write(frequency_out, 1)
        dst.set_band_description(1, "Flood frequency percentage")

    # Save provisional binary label raster
    label_profile = profile.copy()
    label_profile.update(
        count=1,
        dtype="uint8",
        nodata=255,
        compress="lzw"
    )

    label_path = os.path.join(
        OUT_DIR, "karachi_flood_labels_provisional_100m.tif"
    )

    with rasterio.open(
        label_path, "w", **label_profile
    ) as dst:
        dst.write(labels, 1)
        dst.set_band_description(
            1, "0=no detection, 1=flood detected, 255=masked"
        )

    # Save reports
    report_path = os.path.join(
        REPORT_DIR, "flood_label_threshold_analysis.csv"
    )
    report.to_csv(report_path, index=False)

    summary_path = os.path.join(
        REPORT_DIR, "flood_label_validation.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("FLOOD LABEL VALIDATION\n")
        f.write("======================\n")
        f.write(f"Boundary pixels: {boundary_count}\n")
        f.write(f"Valid pixels: {valid_count}\n")
        f.write(f"Coverage: {coverage:.2f}%\n")
        f.write(f"No flood: {no_flood}\n")
        f.write(f"Flood: {flood}\n")
        f.write("Threshold: frequency > 0 percent\n")
        f.write("Labels are provisional, not independently verified.\n")

    print("\nFILES SAVED")
    print(frequency_path)
    print(label_path)
    print(report_path)
    print(summary_path)

    print("\n======================================")
    print("FLOOD LABEL VALIDATION COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
