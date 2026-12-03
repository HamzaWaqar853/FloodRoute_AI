
import json
from pathlib import Path
from collections import Counter

cache_folder = Path("cache")

total_elements = 0
total_ways = 0
total_roads = 0
road_types = Counter()

for file in cache_folder.glob("*.json"):
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    elements = data.get("elements", [])
    ways = [e for e in elements if e.get("type") == "way"]

    roads = [
        way for way in ways
        if way.get("tags", {}).get("highway")
    ]

    total_elements += len(elements)
    total_ways += len(ways)
    total_roads += len(roads)

    for road in roads:
        road_types[road["tags"]["highway"]] += 1

    print(f"\nFile: {file.name}")
    print("Total elements:", len(elements))
    print("Ways:", len(ways))
    print("Roads:", len(roads))

print("\n================================")
print("TOTAL OSM CACHE ANALYSIS")
print("================================")
print("Total elements:", total_elements)
print("Total ways:", total_ways)
print("Total road ways:", total_roads)

print("\nRoad categories:")
for category, count in road_types.most_common():
    print(f"{category}: {count}")
