
import os
import numpy as np
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt

from rasterio.plot import plotting_extent
from rasterio.features import geometry_mask
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.path.join(BASE, "data", "processed")
MAPS = os.path.join(BASE, "outputs", "maps")
REPORTS = os.path.join(BASE, "reports")

os.makedirs(MAPS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

LABEL_FILE = os.path.join(
    DATA, "karachi_flood_event_labels_100m.tif"
)

FREQUENCY_FILE = os.path.join(
    DATA, "karachi_flood_observation_frequency_100m.tif"
)

COUNT_FILE = os.path.join(
    DATA, "karachi_valid_observation_count_100m.tif"
)

BOUNDARY_FILE = os.path.join(
    DATA, "karachi_division_clean.geojson"
)


print("=" * 65)
print("FLOODROUTE AI - FLOOD LABEL VISUAL QUALITY CHECK")
print("=" * 65)


# ------------------------------------------------
# 1. LOAD RASTERS
# ------------------------------------------------

with rasterio.open(LABEL_FILE) as src:
    labels = src.read(1)
    transform = src.transform
    crs = src.crs
    extent = plotting_extent(src)

with rasterio.open(FREQUENCY_FILE) as src:
    frequency = src.read(1)

with rasterio.open(COUNT_FILE) as src:
    observation_count = src.read(1)


# ------------------------------------------------
# 2. LOAD BOUNDARY
# ------------------------------------------------

boundary = gpd.read_file(BOUNDARY_FILE)
boundary = boundary.to_crs(crs)

inside = geometry_mask(
    boundary.geometry,
    out_shape=labels.shape,
    transform=transform,
    invert=True
)

labels_inside = np.ma.masked_where(
    ~inside, labels
)

observed = (
    inside &
    ((labels == 0) | (labels == 1))
)

unobserved = inside & (labels == 255)


# ------------------------------------------------
# 3. PRINT VALIDATION SUMMARY
# ------------------------------------------------

total_boundary = int(inside.sum())
flood = int(((labels == 1) & inside).sum())
no_flood = int(((labels == 0) & inside).sum())
missing = int(unobserved.sum())

coverage = observed.sum() / total_boundary * 100
flood_percentage = flood / observed.sum() * 100

print("\nSPATIAL VALIDATION")
print("Boundary pixels:", total_boundary)
print("Flood pixels:", flood)
print("No-flood pixels:", no_flood)
print("Unobserved inside boundary:", missing)
print(f"Observed coverage: {coverage:.2f}%")
print(f"Flood percentage: {flood_percentage:.2f}%")


# ------------------------------------------------
# 4. MAP 1 - FLOOD EVENT LABELS
# ------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 9))

cmap = ListedColormap([
    "#d9d9d9",  # No flood
    "#e31a1c",  # Flood
    "#ffffff"   # Unobserved
])

norm = BoundaryNorm(
    [-0.5, 0.5, 1.5, 255.5],
    cmap.N
)

ax.imshow(
    labels_inside,
    cmap=cmap,
    norm=norm,
    extent=extent,
    origin="upper"
)

boundary.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

legend = [
    Patch(color="#e31a1c", label="Flood"),
    Patch(color="#d9d9d9", label="No Flood"),
    Patch(color="#ffffff", label="Unobserved")
]

ax.legend(handles=legend, loc="lower right")
ax.set_title("Karachi Flood Event Labels - 2022")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

plt.tight_layout()

plt.savefig(
    os.path.join(MAPS, "karachi_flood_event_labels.png"),
    dpi=300
)

plt.close()


# ------------------------------------------------
# 5. MAP 2 - DATA COVERAGE
# ------------------------------------------------

coverage_map = np.full(
    labels.shape,
    np.nan,
    dtype=np.float32
)

coverage_map[observed] = 1
coverage_map[unobserved] = 0

fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(
    coverage_map,
    cmap="RdYlGn",
    vmin=0,
    vmax=1,
    extent=extent,
    origin="upper"
)

boundary.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

cbar = plt.colorbar(im, ax=ax, shrink=0.7)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["Unobserved", "Observed"])

ax.set_title("Karachi Flood Data Coverage")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

plt.tight_layout()

plt.savefig(
    os.path.join(MAPS, "karachi_flood_data_coverage.png"),
    dpi=300
)

plt.close()


# ------------------------------------------------
# 6. MAP 3 - FLOOD OBSERVATION FREQUENCY
# ------------------------------------------------

frequency_map = np.ma.masked_where(
    (~inside) | (frequency == -9999),
    frequency
)

fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(
    frequency_map,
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

cbar = plt.colorbar(im, ax=ax, shrink=0.7)
cbar.set_label("Flood observations (%)")

ax.set_title("Karachi Flood Observation Frequency")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

plt.tight_layout()

plt.savefig(
    os.path.join(MAPS, "karachi_flood_frequency.png"),
    dpi=300
)

plt.close()


# ------------------------------------------------
# 7. SAVE QUALITY REPORT
# ------------------------------------------------

report = f"""
FLOODROUTE AI - VISUAL QUALITY CHECK

CRS: {crs}

Boundary pixels: {total_boundary}
Flood pixels: {flood}
No-flood pixels: {no_flood}
Unobserved pixels inside boundary: {missing}

Observed coverage: {coverage:.2f}%
Flood percentage: {flood_percentage:.2f}%

Generated maps:
1. karachi_flood_event_labels.png
2. karachi_flood_data_coverage.png
3. karachi_flood_frequency.png

Note:
Unobserved pixels are not classified as no-flood.
Flood labels represent detection at least once
during the available observation period.
"""

with open(
    os.path.join(REPORTS, "flood_visual_quality_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report)


print("\nMAPS GENERATED SUCCESSFULLY")
print("Location:", MAPS)

print("\n1. karachi_flood_event_labels.png")
print("2. karachi_flood_data_coverage.png")
print("3. karachi_flood_frequency.png")

print("\nVISUAL QUALITY CHECK COMPLETED")
print("=" * 65)
