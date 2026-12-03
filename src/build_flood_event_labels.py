
import os
import glob
import numpy as np
import rasterio
import geopandas as gpd

from rasterio.warp import reproject, transform_bounds
from rasterio.enums import Resampling
from rasterio.features import geometry_mask


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASK_FOLDER = os.path.join(
    BASE, "data", "raw", "FLOOD-HM-MASKED"
)

TARGET_RASTER = os.path.join(
    BASE, "data", "processed",
    "karachi_aligned_features_100m.tif"
)

BOUNDARY_FILE = os.path.join(
    BASE, "data", "processed",
    "karachi_division_clean.geojson"
)

OUTPUT_FOLDER = os.path.join(
    BASE, "data", "processed"
)

REPORT_FOLDER = os.path.join(BASE, "reports")


os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)


print("=" * 65)
print("FLOODROUTE AI - BUILD FINAL EVENT LABELS")
print("=" * 65)


# --------------------------------------------------
# 1. LOAD TARGET GRID
# --------------------------------------------------

with rasterio.open(TARGET_RASTER) as target:

    target_crs = target.crs
    target_transform = target.transform
    height = target.height
    width = target.width
    profile = target.profile.copy()
    target_bounds = target.bounds

print("\nTARGET GRID")
print("CRS:", target_crs)
print("Dimensions:", width, "x", height)


# --------------------------------------------------
# 2. LOAD KARACHI BOUNDARY
# --------------------------------------------------

boundary = gpd.read_file(BOUNDARY_FILE)
boundary = boundary.to_crs(target_crs)

boundary_mask = geometry_mask(
    boundary.geometry,
    out_shape=(height, width),
    transform=target_transform,
    invert=True
)

boundary_pixels = int(boundary_mask.sum())

print("Karachi boundary pixels:", boundary_pixels)


# --------------------------------------------------
# 3. INITIALIZE OBSERVATION COUNTERS
# --------------------------------------------------

flood_observations = np.zeros(
    (height, width), dtype=np.uint16
)

no_flood_observations = np.zeros(
    (height, width), dtype=np.uint16
)

valid_observations = np.zeros(
    (height, width), dtype=np.uint16
)


# --------------------------------------------------
# 4. FIND ALL MASK FILES
# --------------------------------------------------

files = sorted(
    glob.glob(
        os.path.join(MASK_FOLDER, "**", "*.tif"),
        recursive=True
    )
)

print("\nTotal TIFF files:", len(files))


# --------------------------------------------------
# 5. PROCESS EACH MASK
# --------------------------------------------------

processed_files = 0
errors = []

for index, file_path in enumerate(files, start=1):

    try:

        with rasterio.open(file_path) as src:

            if src.crs is None:
                continue

            source_bounds = transform_bounds(
                src.crs,
                target_crs,
                *src.bounds
            )

            # Skip files outside Karachi target grid
            intersects = not (
                source_bounds[2] <= target_bounds.left or
                source_bounds[0] >= target_bounds.right or
                source_bounds[3] <= target_bounds.bottom or
                source_bounds[1] >= target_bounds.top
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

            valid = (
                (destination == 0) |
                (destination == 1)
            ) & boundary_mask

            flood = (
                (destination == 1) &
                boundary_mask
            )

            no_flood = (
                (destination == 0) &
                boundary_mask
            )

            valid_observations[valid] += 1
            flood_observations[flood] += 1
            no_flood_observations[no_flood] += 1

            if valid.any():
                processed_files += 1

                print(
                    f"[{index}/{len(files)}] "
                    f"{os.path.basename(file_path)}"
                )

    except Exception as error:
        errors.append(
            f"{os.path.basename(file_path)}: {error}"
        )


# --------------------------------------------------
# 6. CREATE FINAL EVENT LABELS
# --------------------------------------------------

observed = (
    (valid_observations > 0) &
    boundary_mask
)

ever_flooded = (
    (flood_observations > 0) &
    boundary_mask
)

ever_no_flood = (
    (no_flood_observations > 0) &
    boundary_mask
)

both_classes = ever_flooded & ever_no_flood

labels = np.full(
    (height, width),
    255,
    dtype=np.uint8
)

# Flooded at least once = 1
labels[ever_flooded] = 1

# Observed but never flooded = 0
labels[observed & ~ever_flooded] = 0


# --------------------------------------------------
# 7. CALCULATE OBSERVATION FREQUENCY
# --------------------------------------------------

frequency = np.full(
    (height, width),
    -9999,
    dtype=np.float32
)

frequency[observed] = (
    flood_observations[observed].astype(np.float32)
    /
    valid_observations[observed].astype(np.float32)
) * 100


# --------------------------------------------------
# 8. SAVE OUTPUT RASTERS
# --------------------------------------------------

label_profile = profile.copy()
label_profile.update(
    count=1,
    dtype="uint8",
    nodata=255,
    compress="lzw"
)

label_path = os.path.join(
    OUTPUT_FOLDER,
    "karachi_flood_event_labels_100m.tif"
)

with rasterio.open(label_path, "w", **label_profile) as dst:
    dst.write(labels, 1)


frequency_profile = profile.copy()
frequency_profile.update(
    count=1,
    dtype="float32",
    nodata=-9999,
    compress="lzw"
)

frequency_path = os.path.join(
    OUTPUT_FOLDER,
    "karachi_flood_observation_frequency_100m.tif"
)

with rasterio.open(
    frequency_path, "w", **frequency_profile
) as dst:
    dst.write(frequency, 1)


count_profile = profile.copy()
count_profile.update(
    count=1,
    dtype="uint16",
    nodata=65535,
    compress="lzw"
)

count_array = valid_observations.copy()
count_array[~boundary_mask] = 65535

count_path = os.path.join(
    OUTPUT_FOLDER,
    "karachi_valid_observation_count_100m.tif"
)

with rasterio.open(count_path, "w", **count_profile) as dst:
    dst.write(count_array, 1)


# --------------------------------------------------
# 9. FINAL VALIDATION
# --------------------------------------------------

flood_pixels = int((labels == 1).sum())
no_flood_pixels = int((labels == 0).sum())
unobserved_pixels = int((labels == 255).sum())

observed_pixels = flood_pixels + no_flood_pixels

coverage = (
    observed_pixels / boundary_pixels * 100
    if boundary_pixels else 0
)

flood_percentage = (
    flood_pixels / observed_pixels * 100
    if observed_pixels else 0
)

conflict_pixels = int(both_classes.sum())


report = f"""
FLOODROUTE AI - FINAL EVENT LABEL VALIDATION

Target CRS: {target_crs}
Grid dimensions: {width} x {height}

Boundary pixels: {boundary_pixels}
Files processed: {processed_files}
Files with errors: {len(errors)}

Observed pixels: {observed_pixels}
Unobserved pixels: {unobserved_pixels}
Boundary coverage: {coverage:.2f}%

Flood pixels (1): {flood_pixels}
No-flood pixels (0): {no_flood_pixels}
Flood percentage among observed pixels: {flood_percentage:.2f}%

Pixels observed in both classes: {conflict_pixels}

Label rule:
1 = Flood detected in at least one valid observation
0 = Observed, but flood never detected
255 = No valid observation

Resampling: Nearest neighbour
Source: TU Wien Pakistan 2022 flood masks
"""


report_path = os.path.join(
    REPORT_FOLDER,
    "final_flood_label_validation.txt"
)

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

print("\n" + "=" * 65)
print("FINAL EVENT LABEL VALIDATION")
print("=" * 65)

print(report)

if errors:
    print("\nERROR DETAILS:")
    for error in errors:
        print(error)

print("\nOUTPUT FILES")
print(label_path)
print(frequency_path)
print(count_path)
print(report_path)

print("\nVALIDATION COMPLETED")
print("=" * 65)
