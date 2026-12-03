
import geopandas as gpd
from shapely.ops import unary_union

district_file = "data/processed/karachi_districts_clean.geojson"
division_file = "data/processed/karachi_division_clean.geojson"

# Load both datasets
districts = gpd.read_file(district_file)
division = gpd.read_file(division_file)

# Project both to meters for area calculations
districts = districts.to_crs(epsg=32642)
division = division.to_crs(epsg=32642)

# Create combined geometries
district_geometries = list(districts.geometry)
district_union = unary_union(district_geometries)
division_geometry = unary_union(division.geometry)

# Calculate areas
district_sum = sum(g.area for g in district_geometries) / 1e6
district_union_area = district_union.area / 1e6
division_area = division_geometry.area / 1e6

# Check overlaps between districts
print("DISTRICT OVERLAP CHECK")
print("=" * 45)

overlap_found = False

for i in range(len(district_geometries)):
    for j in range(i + 1, len(district_geometries)):
        intersection = district_geometries[i].intersection(
            district_geometries[j]
        )

        overlap_area = intersection.area / 1e6

        if overlap_area > 0.001:
            overlap_found = True
            print(
                districts.iloc[i]["District"],
                "and",
                districts.iloc[j]["District"],
                "overlap:",
                round(overlap_area, 4),
                "km2"
            )

if not overlap_found:
    print("No significant district overlaps found.")

# Compare districts with division boundary
inside = district_union.intersection(division_geometry)
outside = district_union.difference(division_geometry)
missing = division_geometry.difference(district_union)

print("\nAREA COMPARISON")
print("=" * 45)
print("Districts combined area:", round(district_sum, 2), "km2")
print("District union area:", round(district_union_area, 2), "km2")
print("Division boundary area:", round(division_area, 2), "km2")

print("\nCOVERAGE CHECK")
print("=" * 45)
print("District area inside division:", round(inside.area / 1e6, 2), "km2")
print("District area outside division:", round(outside.area / 1e6, 2), "km2")
print("Division area not covered:", round(missing.area / 1e6, 2), "km2")

print("\nVerification completed!")
