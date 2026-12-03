
import os
import json
import ee

PROJECT_ID = "floodroute-ai-project"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BOUNDARY_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "karachi_division_clean.geojson"
)

ee.Initialize(project=PROJECT_ID)

with open(BOUNDARY_FILE, "r", encoding="utf-8") as f:
    geojson = json.load(f)

boundary = ee.FeatureCollection(geojson).geometry()

# Load elevation and slope
dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
slope = ee.Terrain.slope(dem).rename("slope")

# Convert BOTH bands to Float32
dem = dem.toFloat()
slope = slope.toFloat()

# Combine compatible bands
terrain = dem.addBands(slope).clip(boundary)

# Export
task = ee.batch.Export.image.toDrive(
    image=terrain,
    description="Karachi_SRTM_Elevation_Slope_FIXED",
    folder="FloodRoute_AI_Exports",
    fileNamePrefix="Karachi_SRTM_Elevation_Slope",
    region=boundary,
    scale=30,
    maxPixels=1e13,
    fileFormat="GeoTIFF"
)

task.start()

print("SRTM export restarted successfully!")
print("Task ID:", task.id)
