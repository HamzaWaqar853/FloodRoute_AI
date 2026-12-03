
import geopandas as gpd
from shapely import make_valid
from pathlib import Path

input_file = Path("data/raw/karachi_districts_arcgis.geojson")
output_file = Path("data/processed/karachi_districts_clean.geojson")

# Load original data
gdf = gpd.read_file(input_file)

print("REPAIRING DISTRICT GEOMETRIES")
print("=" * 40)

# Repair invalid geometries
for index, row in gdf.iterrows():
    if not row.geometry.is_valid:
        print(f"Repairing: {row['District']}")

        repaired = make_valid(row.geometry)

        # Keep polygonal components only
        if repaired.geom_type == "GeometryCollection":
            polygons = [
                geom for geom in repaired.geoms
                if geom.geom_type in ["Polygon", "MultiPolygon"]
            ]

            repaired = gpd.GeoSeries(
                polygons, crs=gdf.crs
            ).union_all()

        gdf.at[index, "geometry"] = repaired

# Verify all geometries
print("\nFINAL VALIDATION")

for _, row in gdf.iterrows():
    print(
        row["District"],
        "| Type:", row.geometry.geom_type,
        "| Valid:", row.geometry.is_valid
    )

# Save separately
output_file.parent.mkdir(parents=True, exist_ok=True)
gdf.to_file(output_file, driver="GeoJSON")

# Calculate repaired areas
projected = gdf.to_crs(epsg=32642)

print("\nDISTRICT AREAS AFTER REPAIR")

for index, row in projected.iterrows():
    area = row.geometry.area / 1_000_000
    print(f"{row['District']}: {area:.2f} km2")

print("\nClean file saved:", output_file)
