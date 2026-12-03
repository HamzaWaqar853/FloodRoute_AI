
import ee
import folium
from pathlib import Path

# 1. Initialize Earth Engine
PROJECT_ID = "floodroute-ai-project"
ee.Initialize(project=PROJECT_ID)

# 2. Karachi study area
karachi = ee.Geometry.Rectangle([
    66.7, 24.7,
    67.5, 25.4
])

# 3. Load CHIRPS daily rainfall data
chirps = (
    ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    .filterBounds(karachi)
    .filterDate("2022-07-01", "2022-09-01")
    .select("precipitation")
)

# 4. Calculate monthly rainfall accumulation
july_rain = (
    chirps.filterDate("2022-07-01", "2022-08-01")
    .sum()
    .clip(karachi)
)

august_rain = (
    chirps.filterDate("2022-08-01", "2022-09-01")
    .sum()
    .clip(karachi)
)

# 5. Calculate average rainfall over study area
def get_average(image):
    result = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=karachi,
        scale=5566,
        maxPixels=1e9
    )
    return result.get("precipitation").getInfo()

july_average = get_average(july_rain)
august_average = get_average(august_rain)

# 6. Create rainfall map
m = folium.Map(
    location=[24.95, 67.05],
    zoom_start=9,
    tiles="CartoDB positron"
)

visualization = {
    "min": 0,
    "max": 300,
    "palette": [
        "white",
        "lightblue",
        "blue",
        "darkblue"
    ]
}

# July layer
july_map = july_rain.getMapId(visualization)

folium.TileLayer(
    tiles=july_map["tile_fetcher"].url_format,
    attr="Google Earth Engine / CHIRPS",
    name="July 2022 Rainfall (mm)",
    overlay=True
).add_to(m)

# August layer
august_map = august_rain.getMapId(visualization)

folium.TileLayer(
    tiles=august_map["tile_fetcher"].url_format,
    attr="Google Earth Engine / CHIRPS",
    name="August 2022 Rainfall (mm)",
    overlay=True
).add_to(m)

folium.LayerControl().add_to(m)

# 7. Save map
output_folder = Path("outputs/maps")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "karachi_rainfall.html"
m.save(str(output_file))

# 8. Display results
print("-----------------------------------")
print("FloodRoute AI - CHIRPS Rainfall")
print("-----------------------------------")
print("July average rainfall:", july_average, "mm")
print("August average rainfall:", august_average, "mm")
print("Rainfall map saved:", output_file.resolve())
print("Rainfall analysis completed!")