
import os
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
import joblib

from rasterio.features import geometry_mask
from rasterio.plot import plotting_extent


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_FILE = os.path.join(
    BASE, "data", "processed",
    "karachi_aligned_features_100m.tif"
)

BOUNDARY_FILE = os.path.join(
    BASE, "data", "processed",
    "karachi_division_clean.geojson"
)

MODEL_FILE = os.path.join(
    BASE, "models", "best_flood_model.joblib"
)

MAP_DIR = os.path.join(BASE, "outputs", "maps")
REPORT_DIR = os.path.join(BASE, "reports")

os.makedirs(MAP_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 65)
print("FLOODROUTE AI - KARACHI FLOOD PROBABILITY MAPPING")
print("=" * 65)


# --------------------------------------------------
# 1. LOAD TRAINED MODEL
# --------------------------------------------------

saved = joblib.load(MODEL_FILE)

model = saved["model"]
model_name = saved["model_name"]
feature_columns = saved["feature_columns"]

print("\nBest model:", model_name)


# --------------------------------------------------
# 2. LOAD PREDICTOR RASTER
# --------------------------------------------------

with rasterio.open(FEATURE_FILE) as src:

    # Band 1 and 2 are Sentinel-1 VV/VH.
    # Exclude them to reduce circular validation risk.
    raw = src.read([3, 4, 5, 6, 7]).astype(np.float32)

    profile = src.profile.copy()
    transform = src.transform
    crs = src.crs
    height = src.height
    width = src.width
    nodata = src.nodata
    extent = plotting_extent(src)

print("Raster dimensions:", width, "x", height)
print("CRS:", crs)


# --------------------------------------------------
# 3. LOAD KARACHI BOUNDARY
# --------------------------------------------------

boundary = gpd.read_file(BOUNDARY_FILE)
boundary = boundary.to_crs(crs)

inside = geometry_mask(
    boundary.geometry,
    out_shape=(height, width),
    transform=transform,
    invert=True
)

print("Karachi boundary pixels:", int(inside.sum()))


# --------------------------------------------------
# 4. PREPARE PREDICTORS
# --------------------------------------------------

flat = raw.reshape(5, -1).T

valid = (
    inside.reshape(-1) &
    np.all(np.isfinite(flat), axis=1)
)

if nodata is not None:
    valid &= np.all(flat != nodata, axis=1)

valid_indices = np.flatnonzero(valid)

print("Pixels with valid predictors:", len(valid_indices))

if len(valid_indices) == 0:
    raise ValueError("No valid predictor pixels found.")


df = pd.DataFrame(
    flat[valid],
    columns=[
        "Rainfall_mm",
        "Elevation_m",
        "Slope_degree",
        "Landcover_class",
        "Water_occurrence"
    ]
)

df["Landcover_class"] = (
    df["Landcover_class"]
    .round()
    .astype(int)
    .astype(str)
)

X = pd.get_dummies(
    df,
    columns=["Landcover_class"],
    dtype=float
)

# Match the exact training columns and their order.
X = X.reindex(
    columns=feature_columns,
    fill_value=0
)


# --------------------------------------------------
# 5. PREDICT IN CHUNKS
# --------------------------------------------------

print("\nPredicting flood-label probabilities...")

probabilities = np.full(
    height * width,
    -9999,
    dtype=np.float32
)

chunk_size = 50000

for start in range(0, len(X), chunk_size):

    end = min(start + chunk_size, len(X))

    chunk = X.iloc[start:end]

    prediction = model.predict_proba(chunk)[:, 1]

    probabilities[
        valid_indices[start:end]
    ] = prediction.astype(np.float32)

    print(
        f"Processed {end:,} / {len(X):,} pixels"
    )


probability_map = probabilities.reshape(height, width)


# --------------------------------------------------
# 6. CREATE RELATIVE RISK CLASSES
# --------------------------------------------------

valid_probability = probability_map[
    probability_map != -9999
]

# Relative quartiles: these are not calibrated
# absolute flood-risk thresholds.
q25, q50, q75 = np.quantile(
    valid_probability,
    [0.25, 0.50, 0.75]
)

risk_map = np.full(
    (height, width),
    255,
    dtype=np.uint8
)

valid_map = probability_map != -9999

risk_map[
    valid_map &
    (probability_map <= q25)
] = 1

risk_map[
    valid_map &
    (probability_map > q25) &
    (probability_map <= q50)
] = 2

risk_map[
    valid_map &
    (probability_map > q50) &
    (probability_map <= q75)
] = 3

risk_map[
    valid_map &
    (probability_map > q75)
] = 4


# --------------------------------------------------
# 7. SAVE PROBABILITY RASTER
# --------------------------------------------------

probability_profile = profile.copy()

probability_profile.update(
    count=1,
    dtype="float32",
    nodata=-9999,
    compress="lzw"
)

probability_file = os.path.join(
    BASE, "data", "processed",
    "karachi_flood_probability_2022.tif"
)

with rasterio.open(
    probability_file, "w", **probability_profile
) as dst:
    dst.write(probability_map, 1)


# --------------------------------------------------
# 8. SAVE RELATIVE RISK RASTER
# --------------------------------------------------

risk_profile = profile.copy()

risk_profile.update(
    count=1,
    dtype="uint8",
    nodata=255,
    compress="lzw"
)

risk_file = os.path.join(
    BASE, "data", "processed",
    "karachi_relative_flood_risk_2022.tif"
)

with rasterio.open(
    risk_file, "w", **risk_profile
) as dst:
    dst.write(risk_map, 1)


# --------------------------------------------------
# 9. GENERATE PROBABILITY MAP
# --------------------------------------------------

masked_probability = np.ma.masked_where(
    probability_map == -9999,
    probability_map * 100
)

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(
    masked_probability,
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    extent=extent,
    origin="upper"
)

boundary.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

colorbar = plt.colorbar(image, ax=ax, shrink=0.75)
colorbar.set_label("Predicted probability of 2022 flood label (%)")

ax.set_title(
    "Karachi - Predicted 2022 Flood-Label Probability"
)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

plt.tight_layout()

probability_png = os.path.join(
    MAP_DIR, "karachi_flood_probability_map.png"
)

plt.savefig(probability_png, dpi=300)
plt.close()


# --------------------------------------------------
# 10. GENERATE RELATIVE RISK MAP
# --------------------------------------------------

masked_risk = np.ma.masked_where(
    risk_map == 255,
    risk_map
)

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(
    masked_risk,
    cmap="YlOrRd",
    vmin=1,
    vmax=4,
    extent=extent,
    origin="upper",
    interpolation="nearest"
)

boundary.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

colorbar = plt.colorbar(image, ax=ax, shrink=0.75)
colorbar.set_ticks([1, 2, 3, 4])
colorbar.set_ticklabels([
    "Relatively lower",
    "Lower-middle",
    "Upper-middle",
    "Relatively higher"
])

ax.set_title(
    "Karachi - Relative Flood-Label Probability Classes"
)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

plt.tight_layout()

risk_png = os.path.join(
    MAP_DIR, "karachi_relative_flood_risk_map.png"
)

plt.savefig(risk_png, dpi=300)
plt.close()


# --------------------------------------------------
# 11. SAVE SUMMARY REPORT
# --------------------------------------------------

report = f"""
FLOODROUTE AI - FLOOD PROBABILITY MAPPING REPORT

Model: {model_name}

Target:
Probability of the 2022 flood-event label.

Predictors:
Rainfall, Elevation, Slope, Landcover, Water occurrence.

Sentinel-1 VV/VH:
Excluded from predictors.

Grid:
{width} x {height}

CRS:
{crs}

Valid prediction pixels:
{len(valid_probability)}

Probability statistics:
Minimum: {valid_probability.min():.6f}
Mean: {valid_probability.mean():.6f}
Median: {np.median(valid_probability):.6f}
Maximum: {valid_probability.max():.6f}

Relative probability quartile thresholds:
Q25: {q25:.6f}
Q50: {q50:.6f}
Q75: {q75:.6f}

Relative risk classes:
1 = Relatively lower
2 = Lower-middle
3 = Upper-middle
4 = Relatively higher
255 = No valid prediction

IMPORTANT:
These classes are relative to this prediction map.
They are not calibrated absolute flood-risk categories.
Predictions outside observed label coverage are spatial extrapolations.
This is not a live or future flood forecast.

Output rasters:
{probability_file}
{risk_file}

Output maps:
{probability_png}
{risk_png}
"""

report_file = os.path.join(
    REPORT_DIR, "flood_probability_mapping_report.txt"
)

with open(report_file, "w", encoding="utf-8") as f:
    f.write(report)


# --------------------------------------------------
# 12. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 65)
print("FLOOD PROBABILITY MAPPING COMPLETED")
print("=" * 65)

print("Model:", model_name)
print("Valid prediction pixels:", len(valid_probability))

print("\nProbability statistics:")
print("Minimum:", round(float(valid_probability.min()), 4))
print("Mean:", round(float(valid_probability.mean()), 4))
print("Median:", round(float(np.median(valid_probability)), 4))
print("Maximum:", round(float(valid_probability.max()), 4))

print("\nRelative quartile thresholds:")
print("Q25:", round(float(q25), 4))
print("Q50:", round(float(q50), 4))
print("Q75:", round(float(q75), 4))

print("\nSaved maps:")
print(probability_png)
print(risk_png)

print("\nSaved rasters:")
print(probability_file)
print(risk_file)

print("\nReport:", report_file)

print("\nIMPORTANT: This is 2022 event-label probability,")
print("not a live or future flood forecast.")

print("\nSUCCESS")
print("=" * 65)
