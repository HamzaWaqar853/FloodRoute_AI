
import rasterio
import numpy as np
from rasterio.warp import transform_bounds

raster_path = "data/raw/flood_frequency.tif"

print("=" * 55)
print("FLOOD RASTER - DETAILED INSPECTION")
print("=" * 55)

with rasterio.open(raster_path) as src:
    data = src.read(1, masked=True)

    print("\nRASTER INFORMATION")
    print("CRS:", src.crs)
    print("Dimensions:", src.width, "x", src.height)
    print("NoData:", src.nodata)
    print("Resolution:", src.res)
    print("Bounds:", src.bounds)

    bounds_utm = transform_bounds(
        src.crs,
        "EPSG:32642",
        *src.bounds
    )
    print("Bounds in UTM:", bounds_utm)

    valid = data.compressed()
    valid = valid[np.isfinite(valid)]

    print("\nVALID PIXEL STATISTICS")
    print("Valid pixels:", len(valid))

    if len(valid) > 0:
        print("Minimum:", valid.min())
        print("Maximum:", valid.max())
        print("Mean:", valid.mean())
        print("Median:", np.median(valid))

        print("\nFREQUENCY VALUE COUNTS")
        for threshold in [0, 1, 5, 10, 15, 25, 50, 75, 90]:
            count = np.count_nonzero(valid >= threshold)
            print(f">= {threshold}%: {count:,} pixels")

    print("\nINSPECTION COMPLETED")
