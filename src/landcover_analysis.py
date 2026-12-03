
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

# 3. Load Dynamic World dataset
dynamic_world = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(karachi)
    .filterDate("2022-07-01", "2022-09-01")
    .select("label")
)

# 4. Create most common land-cover class
landcover = dynamic_world.mode().clip(karachi)

# 5. Count available observations
image_count = dynamic_world.size().getInfo()

# 6. Calculate land-cover class areas
area_image = (
    ee.Image.pixelArea()
    .addBands(landcover.rename("class"))
)

area_stats = area_image.reduceRegion(
    reducer=ee.Reducer.sum().group(
        groupField=1,
        groupName="class"
    ),
    geometry=karachi,
    scale=10,
    maxPixels=1e10,
    tileScale=4
).getInfo()

# 7. Land-cover class names
classes = {
    0: "Water",
    1: "Trees",
    2: "Grass",
    3: "Flooded Vegetation",
    4: "Crops",
    5: "Shrub and Scrub",
    6: "Built Area",
    7: "Bare Ground",
    8: "Snow and Ice"
}

# Dynamic World class colors
palette = [
    "419BDF", "397D49", "88B053",
    "7A87C6", "E49635", "DFC35A",
    "C4281B", "A59B8F", "B39FE1"
]

# 8. Create interactive map
m = folium.Map(
    location=[24.95, 67.05],
    zoom_start=10,
    tiles=None
)

visualization = {
    "min": 0,
    "max": 8,
    "palette": palette
}

landcover_map = landcover.getMapId(visualization)

folium.TileLayer(
    tiles=landcover_map["tile_fetcher"].url_format,
    attr="Google Earth Engine - Dynamic World",
    name="Land Cover 2022",
    overlay=True
).add_to(m)

folium.LayerControl().add_to(m)

# 9. Save map
output_folder = Path("outputs/maps")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "karachi_landcover.html"
m.save(str(output_file))

# 10. Print results
print("-----------------------------------")
print("FloodRoute AI - Land Cover Analysis")
print("-----------------------------------")

print("Total satellite observations:", image_count)

print("\nLand Cover Area Statistics:")

for group in area_stats.get("groups", []):
    class_id = int(group["class"])
    area_km2 = group["sum"] / 1_000_000

    print(
        classes.get(class_id, "Unknown"),
        ":", round(area_km2, 2), "km2"
    )

print("\nMap saved:", output_file.resolve())
print("Land cover analysis completed!")
