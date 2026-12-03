
import ee
import folium
from pathlib import Path

# Initialize Earth Engine
PROJECT_ID = "floodroute-ai-project"
ee.Initialize(project=PROJECT_ID)

# Karachi study area
karachi = ee.Geometry.Rectangle([
    66.7, 24.7,
    67.5, 25.4
])

# Sentinel-1 data
sentinel1 = (
    ee.ImageCollection("COPERNICUS/S1_GRD")
    .filterBounds(karachi)
    .filterDate("2022-07-01", "2022-09-01")
    .filter(ee.Filter.eq("instrumentMode", "IW"))
    .filter(
        ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VV"
        )
    )
    .filter(
        ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VH"
        )
    )
)

# Create median radar composite
composite = sentinel1.median().clip(karachi)

vv = composite.select("VV")
vh = composite.select("VH")

# Historical permanent-water occurrence
water_history = (
    ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    .select("occurrence")
)

# Exploratory water-candidate thresholds
# These are initial thresholds, not validated flood labels.
water_candidates = (
    vv.lt(-16)
    .And(vh.lt(-23))
    .And(water_history.lt(10))
    .selfMask()
    .clip(karachi)
)

# Create interactive map
m = folium.Map(
    location=[24.95, 67.05],
    zoom_start=10,
    tiles="CartoDB positron"
)

# VV layer
vv_vis = {"bands": ["VV"], "min": -25, "max": 0}
vv_map = composite.getMapId(vv_vis)

folium.TileLayer(
    tiles=vv_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Sentinel-1 VV",
    overlay=True
).add_to(m)

# VH layer
vh_vis = {"bands": ["VH"], "min": -30, "max": -5}
vh_map = composite.getMapId(vh_vis)

folium.TileLayer(
    tiles=vh_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Sentinel-1 VH",
    overlay=True
).add_to(m)

# Potential water candidates
candidate_vis = {
    "min": 1,
    "max": 1,
    "palette": ["00FFFF"]
}

candidate_map = water_candidates.getMapId(candidate_vis)

folium.TileLayer(
    tiles=candidate_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Potential Water Candidates",
    overlay=True
).add_to(m)

folium.LayerControl().add_to(m)

# Save map
output_folder = Path("outputs/maps")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "karachi_water_candidates.html"
m.save(str(output_file))

print("--------------------------------")
print("FloodRoute AI - Water Detection")
print("--------------------------------")
print("Sentinel-1 images:", sentinel1.size().getInfo())
print("Water candidate layer created!")
print("Map saved at:", output_file.resolve())
print("Note: Exploratory results require validation.")
