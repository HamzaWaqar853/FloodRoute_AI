
import os
import rasterio
from rasterio.warp import transform_bounds

folder = "data/raw/FLOOD-HM-MASKED"

print("=" * 65)
print("FLOODROUTE AI - INDIVIDUAL FLOOD MASK INSPECTION")
print("=" * 65)

if not os.path.exists(folder):
    print("ERROR: Extracted folder not found:", folder)
    raise SystemExit

count = 0
candidates = 0

for root, dirs, files in os.walk(folder):
    for filename in files:

        if not filename.lower().endswith((".tif", ".tiff")):
            continue

        path = os.path.join(root, filename)

        try:
            with rasterio.open(path) as src:
                count += 1

                bounds = transform_bounds(
                    src.crs,
                    "EPSG:32642",
                    *src.bounds
                )

                # Karachi study-area approximate bounds
                karachi = (
                    450000,  # left
                    2730000, # bottom
                    550000,  # right
                    2830000  # top
                )

                overlap = not (
                    bounds[2] < karachi[0] or
                    bounds[0] > karachi[2] or
                    bounds[3] < karachi[1] or
                    bounds[1] > karachi[3]
                )

                if overlap:
                    candidates += 1
                    print("\nPOSSIBLE KARACHI OVERLAP")
                    print("File:", filename)
                    print("CRS:", src.crs)
                    print("Size:", src.width, "x", src.height)
                    print("Bounds UTM:", bounds)
                    print("NoData:", src.nodata)

        except Exception as e:
            print("Could not inspect:", filename)
            print("Reason:", e)

print("\n" + "=" * 65)
print("INSPECTION SUMMARY")
print("Total TIFF files:", count)
print("Possible Karachi overlap:", candidates)
print("INSPECTION COMPLETED")
print("=" * 65)
