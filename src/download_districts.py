
import requests
import json
from pathlib import Path

url = (
    "https://services3.arcgis.com/iuNbZYJOrAYBrPyC/"
    "ArcGIS/rest/services/Karachi_Map_WFL1/"
    "FeatureServer/2/query"
)

params = {
    "where": "1=1",
    "outFields": "*",
    "returnGeometry": "true",
    "outSR": "4326",
    "f": "geojson"
}

print("Downloading Karachi district boundaries...")

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

data = response.json()

if "error" in data:
    raise RuntimeError(data["error"])

features = data.get("features", [])

if not features:
    raise ValueError("No district features received!")

# Save original downloaded data
output_file = Path(
    "data/raw/karachi_districts_arcgis.geojson"
)

output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(data, file)

print("\nDownload successful!")
print("Total district features:", len(features))
print("\nDistrict names:")

for feature in features:
    print("-", feature["properties"].get("District"))

print("\nSaved:", output_file)
