
import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from rasterio.features import geometry_mask
from shapely.geometry import mapping

# ==========================================
# FLOODROUTE AI - PREPROCESSING AND EDA
# ==========================================

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW = os.path.join(BASE, "data", "raw")
BOUNDARY = os.path.join(
    BASE, "data", "processed", "karachi_division_clean.geojson"
)

PROCESSED = os.path.join(BASE, "data", "processed")
GRAPHS = os.path.join(BASE, "outputs", "graphs")
REPORTS = os.path.join(BASE, "reports")

for folder in [PROCESSED, GRAPHS, REPORTS]:
    os.makedirs(folder, exist_ok=True)

TARGET_CRS = "EPSG:32642"
RESOLUTION = 100
NODATA = -9999.0
RANDOM_SEED = 42


def find_file(prefix):
    matches = glob.glob(
        os.path.join(RAW, "**", prefix + "*.tif"),
        recursive=True
    )

    matches += glob.glob(
        os.path.join(RAW, "**", prefix + "*.tiff"),
        recursive=True
    )

    if not matches:
        raise FileNotFoundError(
            f"Missing file starting with: {prefix}"
        )

    if len(matches) > 1:
        print(f"Multiple matches for {prefix}; using: {matches[0]}")

    return matches[0]


def load_boundary():
    if not os.path.exists(BOUNDARY):
        raise FileNotFoundError(BOUNDARY)

    gdf = gpd.read_file(BOUNDARY)

    if gdf.empty:
        raise ValueError("Boundary file is empty.")

    if gdf.crs is None:
        raise ValueError("Boundary CRS is missing.")

    gdf = gdf.to_crs(TARGET_CRS)
    gdf = gdf[gdf.geometry.notnull()]

    return gdf


def prepare_grid(gdf):
    minx, miny, maxx, maxy = gdf.total_bounds

    width = int(np.ceil((maxx - minx) / RESOLUTION))
    height = int(np.ceil((maxy - miny) / RESOLUTION))

    maxx = minx + width * RESOLUTION
    maxy = miny + height * RESOLUTION

    transform = from_bounds(
        minx, miny, maxx, maxy, width, height
    )

    return width, height, transform


def read_and_align(path, band_number, width, height,
                   transform, resampling):

    destination = np.full(
        (height, width), NODATA, dtype=np.float32
    )

    with rasterio.open(path) as src:

        if band_number > src.count:
            raise ValueError(
                f"{path} has only {src.count} bands."
            )

        if src.crs is None:
            raise ValueError(f"CRS missing in {path}")

        reproject(
            source=rasterio.band(src, band_number),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            dst_nodata=NODATA,
            resampling=resampling
        )

    return destination


def main():

    print("\n====================================")
    print("FLOODROUTE AI PREPROCESSING + EDA")
    print("====================================")

    # 1. Load study area
    print("\n1. Loading Karachi Division boundary...")

    gdf = load_boundary()
    width, height, transform = prepare_grid(gdf)

    print("CRS:", TARGET_CRS)
    print("Grid resolution:", RESOLUTION, "metres")
    print("Raster dimensions:", width, "x", height)

    geometries = [
        mapping(geometry)
        for geometry in gdf.geometry
    ]

    inside = geometry_mask(
        geometries,
        out_shape=(height, width),
        transform=transform,
        invert=True
    )

    # 2. Locate source rasters
    print("\n2. Finding downloaded satellite datasets...")

    sentinel_file = find_file("Karachi_Sentinel1_VV_VH_2022")
    rainfall_file = find_file("Karachi_CHIRPS_Rainfall")
    srtm_file = find_file("Karachi_SRTM_Elevation_Slope")
    landcover_file = find_file("Karachi_DynamicWorld_Landcover")
    water_file = find_file("Karachi_JRC_Water_Occurrence")

    # 3. Align datasets
    print("\n3. Aligning all datasets to common grid...")

    layers = {}

    # Sentinel-1: VV and VH
    layers["VV_dB"] = read_and_align(
        sentinel_file, 1, width, height,
        transform, Resampling.average
    )

    layers["VH_dB"] = read_and_align(
        sentinel_file, 2, width, height,
        transform, Resampling.average
    )

    # Rainfall
    layers["Rainfall_mm"] = read_and_align(
        rainfall_file, 1, width, height,
        transform, Resampling.bilinear
    )

    # SRTM: elevation and slope
    layers["Elevation_m"] = read_and_align(
        srtm_file, 1, width, height,
        transform, Resampling.average
    )

    layers["Slope_degree"] = read_and_align(
        srtm_file, 2, width, height,
        transform, Resampling.average
    )

    # Dynamic World categorical land-cover
    layers["Landcover_class"] = read_and_align(
        landcover_file, 1, width, height,
        transform, Resampling.nearest
    )

    # JRC water occurrence
    layers["Water_occurrence"] = read_and_align(
        water_file, 1, width, height,
        transform, Resampling.average
    )

    # 4. Create valid pixel mask
    print("\n4. Checking missing and invalid pixels...")

    stack = np.stack(list(layers.values())).astype(np.float32)

    valid = inside.copy()

    for band in stack:
        valid &= np.isfinite(band)
        valid &= band != NODATA

    valid_count = int(valid.sum())
    inside_count = int(inside.sum())

    print("Pixels inside boundary:", inside_count)
    print("Valid pixels:", valid_count)
    print(
        "Valid coverage:",
        round(valid_count / max(inside_count, 1) * 100, 2),
        "%"
    )

    if valid_count < 100:
        raise RuntimeError(
            "Too few valid pixels. Check raster alignment and files."
        )

    # 5. Save aligned feature raster
    print("\n5. Saving aligned feature raster...")

    output_tif = os.path.join(
        PROCESSED, "karachi_aligned_features_100m.tif"
    )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(layers),
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA,
        "compress": "lzw"
    }

    with rasterio.open(output_tif, "w", **profile) as dst:

        for index, (name, band) in enumerate(layers.items(), 1):
            cleaned = band.copy()
            cleaned[~inside] = NODATA

            dst.write(cleaned, index)
            dst.set_band_description(index, name)

    print("Saved:", output_tif)

    # 6. EDA statistics
    print("\n6. Calculating EDA statistics...")

    rows = []

    for name, band in layers.items():

        values = band[valid]

        rows.append({
            "Feature": name,
            "Count": len(values),
            "Mean": float(np.mean(values)),
            "Std": float(np.std(values)),
            "Min": float(np.min(values)),
            "Median": float(np.median(values)),
            "Max": float(np.max(values))
        })

    stats = pd.DataFrame(rows)

    stats_file = os.path.join(
        REPORTS, "preprocessing_eda_statistics.csv"
    )

    stats.to_csv(stats_file, index=False)

    print(stats.to_string(index=False))
    print("\nStatistics saved:", stats_file)

    # 7. Random sample for EDA
    print("\n7. Creating random sample...")

    rng = np.random.default_rng(RANDOM_SEED)

    valid_indices = np.flatnonzero(valid)
    sample_size = min(100000, len(valid_indices))

    selected = rng.choice(
        valid_indices,
        size=sample_size,
        replace=False
    )

    sample_data = {}

    for name, band in layers.items():
        sample_data[name] = band.ravel()[selected]

    sample_df = pd.DataFrame(sample_data)

    sample_file = os.path.join(
        PROCESSED, "karachi_eda_sample.csv"
    )

    sample_df.to_csv(sample_file, index=False)

    print("Sample rows:", sample_size)
    print("Saved:", sample_file)

    # 8. Correlation matrix
    print("\n8. Creating correlation matrix...")

    correlation = sample_df.corr(numeric_only=True)

    correlation_file = os.path.join(
        REPORTS, "feature_correlation.csv"
    )

    correlation.to_csv(correlation_file)

    plt.figure(figsize=(10, 8))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Karachi Division - Feature Correlation")
    plt.tight_layout()

    plt.savefig(
        os.path.join(GRAPHS, "feature_correlation.png"),
        dpi=300
    )

    plt.close()

    # 9. Histograms
    print("\n9. Creating feature distributions...")

    for name in sample_df.columns:

        plt.figure(figsize=(8, 5))

        if name == "Landcover_class":
            values = sample_df[name].value_counts().sort_index()

            plt.bar(
                values.index.astype(str),
                values.values
            )

            plt.xlabel("Dynamic World class ID")
            plt.ylabel("Pixel count")

        else:
            plt.hist(
                sample_df[name],
                bins=40,
                edgecolor="black"
            )

            plt.xlabel(name)
            plt.ylabel("Pixel count")

        plt.title(f"Distribution of {name}")
        plt.tight_layout()

        plt.savefig(
            os.path.join(GRAPHS, f"{name}_distribution.png"),
            dpi=250
        )

        plt.close()

    # 10. Final report
    with open(
        os.path.join(REPORTS, "preprocessing_summary.txt"),
        "w",
        encoding="utf-8"
    ) as f:

        f.write("FLOODROUTE AI - PREPROCESSING SUMMARY\n")
        f.write("-------------------------------------\n")
        f.write(f"Study area: Karachi Division\n")
        f.write(f"CRS: {TARGET_CRS}\n")
        f.write(f"Resolution: {RESOLUTION} metres\n")
        f.write(f"Valid pixels: {valid_count}\n")
        f.write(f"Sample size: {sample_size}\n")
        f.write("Features:\n")

        for name in layers:
            f.write(f"- {name}\n")

        f.write(
            "\nNo historical flood target labels were created.\n"
        )

    print("\n====================================")
    print("PREPROCESSING AND EDA COMPLETED")
    print("====================================")
    print("Feature raster:", output_tif)
    print("EDA graphs:", GRAPHS)
    print("Reports:", REPORTS)


if __name__ == "__main__":
    main()
