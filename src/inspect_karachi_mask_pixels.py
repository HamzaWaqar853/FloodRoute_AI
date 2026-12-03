
import os
import glob
import numpy as np
import geopandas as gpd
import rasterio

from rasterio.warp import reproject, transform_bounds
from rasterio.enums import Resampling
from rasterio.features import geometry_mask

# -------------------------------------------------
# PATHS
# -------------------------------------------------

MASK_FOLDER = "data/raw/FLOOD-HM-MASKED"

PREDICTOR = "data/processed/karachi_aligned_features_100m.tif"

BOUNDARY = "data/processed/karachi_division_clean.geojson"

# -------------------------------------------------
# LOAD STUDY AREA AND TARGET GRID
# -------------------------------------------------

print("=" * 65)
print("FLOODROUTE AI - EXACT KARACHI MASK VALIDATION")
print("=" * 65)

boundary = gpd.read_file(BOUNDARY)

with rasterio.open(PREDICTOR) as target:
    target_crs = target.crs
    target_transform = target.transform
    height = target.height
    width = target.width
    target_bounds = target.bounds

    profile = target.profile

boundary = boundary.to_crs(target_crs)

inside = geometry_mask(
    boundary.geometry,
    out_shape=(height, width),
    transform=target_transform,
    invert=True
)

print("\nTARGET GRID")
print("CRS:", target_crs)
print("Dimensions:", width, "x", height)
print("Karachi boundary pixels:", int(inside.sum()))

# -------------------------------------------------
# FIND ALL TIFF FILES
# -------------------------------------------------

files = glob.glob(
    os.path.join(MASK_FOLDER, "**", "*.tif"),
    recursive=True
)

files += glob.glob(
    os.path.join(MASK_FOLDER, "**", "*.tiff"),
    recursive=True
)

files = sorted(set(files))

print("\nTotal TIFF files:", len(files))

# Track unique locations observed across all files
seen_valid = np.zeros((height, width), dtype=bool)
seen_flood = np.zeros((height, width), dtype=bool)
seen_noflood = np.zeros((height, width), dtype=bool)

valid_files = 0
errors = 0

# -------------------------------------------------
# PROCESS EACH FLOOD MASK
# -------------------------------------------------

for index, path in enumerate(files, start=1):

    filename = os.path.basename(path)

    try:
        with rasterio.open(path) as src:

            # Check whether source bounds intersect target grid
            bounds = transform_bounds(
                src.crs,
                target_crs,
                *src.bounds,
                densify_pts=21
            )

            intersects = not (
                bounds[2] <= target_bounds.left or
                bounds[0] >= target_bounds.right or
                bounds[3] <= target_bounds.bottom or
                bounds[1] >= target_bounds.top
            )

            if not intersects:
                continue

            destination = np.full(
                (height, width),
                255,
                dtype=np.uint8
            )

            reproject(
                source=rasterio.band(src, 1),
                destination=destination,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=target_transform,
                dst_crs=target_crs,
                dst_nodata=255,
                resampling=Resampling.nearest
            )

            # Restrict observations to exact Karachi polygon
            destination[~inside] = 255

            valid = (destination == 0) | (destination == 1)
            flood = destination == 1
            noflood = destination == 0

            valid_count = int(valid.sum())
            flood_count = int(flood.sum())
            noflood_count = int(noflood.sum())

            if valid_count == 0:
                continue

            valid_files += 1

            seen_valid |= valid
            seen_flood |= flood
            seen_noflood |= noflood

            print(
                f"\n[{index}/{len(files)}] {filename}"
            )
            print("Valid pixels:", valid_count)
            print("Flood pixels (1):", flood_count)
            print("No-flood pixels (0):", noflood_count)

            unexpected = np.unique(
                destination[
                    inside & (destination != 255) &
                    (destination != 0) &
                    (destination != 1)
                ]
            )

            if len(unexpected):
                print("Unexpected values:", unexpected.tolist())

    except Exception as error:
        errors += 1
        print("\nERROR:", filename)
        print(str(error))

# -------------------------------------------------
# FINAL SUMMARY
# -------------------------------------------------

print("\n" + "=" * 65)
print("FINAL KARACHI MASK VALIDATION")
print("=" * 65)

print("Files with valid Karachi observations:", valid_files)
print("Files with errors:", errors)

print(
    "Unique Karachi pixels observed:",
    int(seen_valid.sum())
)

print(
    "Pixels observed as flood at least once:",
    int(seen_flood.sum())
)

print(
    "Pixels observed as no-flood at least once:",
    int(seen_noflood.sum())
)

both = seen_flood & seen_noflood

print(
    "Pixels observed in both classes:",
    int(both.sum())
)

print(
    "Karachi boundary coverage (%):",
    round(
        seen_valid.sum() / inside.sum() * 100,
        2
    ) if inside.sum() else 0
)

print("\nVALIDATION COMPLETED")
print("=" * 65)
