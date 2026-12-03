
import ee
import folium
from pathlib import Path

# 1. Initialize Google Earth Engine
PROJECT_ID = "floodroute-ai-project"
ee.Initialize(project=PROJECT_ID)

# 2. Karachi study area
karachi = ee.Geometry.Rectangle([
    66.7, 24.7,
    67.5, 25.4
])

# 3. Load SRTM elevation data (approximately 30m)
dem = (
    ee.Image("USGS/SRTMGL1_003")
    .select("elevation")
    .clip(karachi)
)

# 4. Calculate slope in degrees
slope = ee.Terrain.slope(dem).clip(karachi)

# 5. Calculate elevation statistics
elevation_stats = dem.reduceRegion(
    reducer=ee.Reducer.minMax(),
    geometry=karachi,
    scale=30,
    maxPixels=1e9
).getInfo()

# 6. Calculate average slope
slope_stats = slope.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=karachi,
    scale=30,
    maxPixels=1e9
).getInfo()

# 7. Create interactive map
m = folium.Map(
    location=[24.95, 67.05],
    zoom_start=10,
    tiles="OpenStreetMap"
)

# Elevation visualization
elevation_vis = {
    "min": 0,
    "max": 200,
    "palette": [
        "0000FF",
        "00FFFF",
        "00FF00",
        "FFFF00",
        "FF0000"
    ]
}

elevation_map = dem.getMapId(elevation_vis)

folium.TileLayer(
    tiles=elevation_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="SRTM Elevation (meters)",
    overlay=True
).add_to(m)

# Slope visualization
slope_vis = {
    "min": 0,
    "max": 30,
    "palette": [
        "FFFFFF",
        "FFFF00",
        "FFA500",
        "FF0000"
    ]
}

slope_map = slope.getMapId(slope_vis)

folium.TileLayer(
    tiles=slope_map["tile_fetcher"].url_format,
    attr="Google Earth Engine",
    name="Terrain Slope (degrees)",
    overlay=True
).add_to(m)

folium.LayerControl().add_to(m)

# 8. Save map
output_folder = Path("outputs/maps")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "karachi_dem_analysis.html"
m.save(str(output_file))

# 9. Print results
print("-----------------------------------")
print("FloodRoute AI - SRTM DEM Analysis")
print("-----------------------------------")

print("Minimum elevation:", elevation_stats["elevation_min"], "meters")
print("Maximum elevation:", elevation_stats["elevation_max"], "meters")
print("Average slope:", slope_stats["slope"], "degrees")

print("Map saved:", output_file.resolve())
print("DEM analysis completed successfully!")