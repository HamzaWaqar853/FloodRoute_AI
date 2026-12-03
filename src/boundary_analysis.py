
import json
import folium
from pathlib import Path

input_file = Path("data/processed/karachi_division.geojson")
output_file = Path("outputs/maps/karachi_division_boundary.html")
clean_file = Path("data/processed/karachi_division_clean.geojson")

# Read original extracted boundary
with open(input_file, "r", encoding="utf-8") as file:
    data = json.load(file)

feature = data["features"][0]
geometry = feature["geometry"]

# Remove invalid polygon parts
valid_polygons = []

for polygon in geometry["coordinates"]:
    valid_rings = []

    for ring in polygon:
        # A valid ring needs at least 4 positions,
        # including its closing coordinate.
        if len(ring) < 4:
            continue

        unique_points = set(tuple(point[:2]) for point in ring[:-1])

        if len(unique_points) < 3:
            continue

        # Ensure ring is closed
        if ring[0] != ring[-1]:
            ring = ring + [ring[0]]

        valid_rings.append(ring)

    # Keep polygon only if its exterior ring is valid
    if valid_rings:
        valid_polygons.append(valid_rings)

if not valid_polygons:
    raise ValueError("No valid polygon parts found!")

# Build cleaned MultiPolygon
clean_geometry = {
    "type": "MultiPolygon",
    "coordinates": valid_polygons
}

clean_feature = {
    "type": "Feature",
    "properties": feature["properties"],
    "geometry": clean_geometry
}

clean_data = {
    "type": "FeatureCollection",
    "features": [clean_feature]
}

# Save cleaned boundary separately
clean_file.parent.mkdir(parents=True, exist_ok=True)

with open(clean_file, "w", encoding="utf-8") as file:
    json.dump(clean_data, file)

# Collect coordinates for map bounds
all_points = []

for polygon in valid_polygons:
    for ring in polygon:
        all_points.extend(ring)

lons = [point[0] for point in all_points]
lats = [point[1] for point in all_points]

# Create map
center = [sum(lats) / len(lats), sum(lons) / len(lons)]

m = folium.Map(
    location=center,
    zoom_start=10,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
attr="Esri, HERE, Garmin, © OpenStreetMap contributors"
)

folium.GeoJson(
    clean_data,
    name="Karachi Division Boundary",
    style_function=lambda feature: {
        "fillColor": "#3388ff",
        "color": "blue",
        "weight": 3,
        "fillOpacity": 0.15
    },
    tooltip="Karachi Division"
).add_to(m)

m.fit_bounds([
    [min(lats), min(lons)],
    [max(lats), max(lons)]
])

folium.LayerControl().add_to(m)

output_file.parent.mkdir(parents=True, exist_ok=True)
m.save(output_file)

print("Clean boundary and map created successfully!")
print("Original polygon parts:", len(geometry["coordinates"]))
print("Valid polygon parts retained:", len(valid_polygons))
print("Removed invalid parts:", len(geometry["coordinates"]) - len(valid_polygons))
print("Clean boundary:", clean_file)
print("Map:", output_file)
