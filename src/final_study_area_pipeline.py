
import os
import json
import csv
import ee
import folium

# ==========================================
# FLOODROUTE AI - FINAL STUDY AREA PIPELINE
# ==========================================

PROJECT_ID = "floodroute-ai-project"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BOUNDARY_FILE = os.path.join(
    BASE_DIR, "data", "processed",
    "karachi_division_clean.geojson"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MAP_DIR = os.path.join(OUTPUT_DIR, "maps")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

for folder in [MAP_DIR, REPORT_DIR]:
    os.makedirs(folder, exist_ok=True)


def connect_gee():
    try:
        ee.Initialize(project=PROJECT_ID)
        print("Google Earth Engine connected.")
    except Exception:
        print("GEE authentication required...")
        ee.Authenticate()
        ee.Initialize(project=PROJECT_ID)


def load_boundary():
    if not os.path.exists(BOUNDARY_FILE):
        raise FileNotFoundError(
            f"Boundary file missing: {BOUNDARY_FILE}"
        )

    with open(BOUNDARY_FILE, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    geometry = ee.FeatureCollection(geojson).geometry()

    area = geometry.area(maxError=1).divide(1e6).getInfo()

    print(f"Study area: Karachi Division")
    print(f"Boundary area: {area:.2f} km2")

    return geometry, geojson


def get_statistics(image, geometry, scale, name):
    reducer = (
        ee.Reducer.minMax()
        .combine(ee.Reducer.mean(), sharedInputs=True)
    )

    result = image.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        scale=scale,
        maxPixels=1e13,
        bestEffort=True,
        tileScale=4
    ).getInfo()

    print(f"\n{name} statistics:")
    print(result)

    return result


def export_to_drive(image, geometry, name, scale):
    task = ee.batch.Export.image.toDrive(
        image=image.clip(geometry),
        description=name,
        folder="FloodRoute_AI_Exports",
        fileNamePrefix=name,
        region=geometry,
        scale=scale,
        maxPixels=1e13,
        fileFormat="GeoTIFF"
    )

    task.start()

    print(f"Export started: {name}")
    print(f"Task ID: {task.id}")


def main():
    print("\n================================")
    print("FLOODROUTE AI DATA COLLECTION")
    print("================================")

    connect_gee()
    geometry, geojson = load_boundary()

    statistics = []

    # --------------------------------------
    # 1. SENTINEL-1 SAR
    # --------------------------------------

    print("\n1. Processing Sentinel-1...")

    sentinel = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geometry)
        .filterDate("2022-07-01", "2022-09-01")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation", "VV"
            )
        )
        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation", "VH"
            )
        )
        .select(["VV", "VH"])
    )

    sentinel_count = sentinel.size().getInfo()
    print("Sentinel-1 images:", sentinel_count)

    if sentinel_count == 0:
        raise RuntimeError("No Sentinel-1 images found.")

    sentinel_image = sentinel.median()

    stats = get_statistics(
        sentinel_image, geometry, 100, "Sentinel-1"
    )

    statistics.append({
        "Dataset": "Sentinel-1",
        "Images": sentinel_count,
        "Statistics": str(stats)
    })

    export_to_drive(
        sentinel_image, geometry,
        "Karachi_Sentinel1_VV_VH_2022", 10
    )

    # --------------------------------------
    # 2. CHIRPS RAINFALL
    # --------------------------------------

    print("\n2. Processing CHIRPS rainfall...")

    chirps = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(geometry)
        .filterDate("2022-07-01", "2022-09-01")
        .select("precipitation")
    )

    chirps_count = chirps.size().getInfo()
    print("CHIRPS daily images:", chirps_count)

    rainfall = chirps.sum().rename("rainfall_total_mm")

    stats = get_statistics(
        rainfall, geometry, 5566, "Rainfall"
    )

    statistics.append({
        "Dataset": "CHIRPS Rainfall",
        "Images": chirps_count,
        "Statistics": str(stats)
    })

    export_to_drive(
        rainfall, geometry,
        "Karachi_CHIRPS_Rainfall_Jul_Aug_2022", 5566
    )

    # --------------------------------------
    # 3. SRTM ELEVATION AND SLOPE
    # --------------------------------------

    print("\n3. Processing SRTM elevation...")

    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    slope = ee.Terrain.slope(dem).rename("slope")

    terrain = dem.addBands(slope)

    stats = get_statistics(
        terrain, geometry, 90, "Elevation and slope"
    )

    statistics.append({
        "Dataset": "SRTM DEM and Slope",
        "Images": 1,
        "Statistics": str(stats)
    })

    export_to_drive(
        terrain, geometry,
        "Karachi_SRTM_Elevation_Slope", 30
    )

    # --------------------------------------
    # 4. DYNAMIC WORLD LAND COVER
    # --------------------------------------

    print("\n4. Processing Dynamic World...")

    dynamic_world = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(geometry)
        .filterDate("2022-07-01", "2022-09-01")
        .select("label")
    )

    dw_count = dynamic_world.size().getInfo()
    print("Dynamic World images:", dw_count)

    if dw_count == 0:
        raise RuntimeError("No Dynamic World images found.")

    landcover = (
        dynamic_world
        .reduce(ee.Reducer.mode())
        .rename("landcover_class")
    )

    histogram = landcover.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=geometry,
        scale=100,
        maxPixels=1e13,
        bestEffort=True,
        tileScale=4
    ).getInfo()

    print("Land-cover class histogram:")
    print(histogram)

    statistics.append({
        "Dataset": "Dynamic World",
        "Images": dw_count,
        "Statistics": str(histogram)
    })

    export_to_drive(
        landcover, geometry,
        "Karachi_DynamicWorld_Landcover_2022", 10
    )

    # --------------------------------------
    # 5. JRC SURFACE WATER
    # --------------------------------------

    print("\n5. Processing JRC surface water...")

    water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("occurrence")
    )

    stats = get_statistics(
        water, geometry, 100, "JRC Water Occurrence"
    )

    statistics.append({
        "Dataset": "JRC Surface Water",
        "Images": 1,
        "Statistics": str(stats)
    })

    export_to_drive(
        water, geometry,
        "Karachi_JRC_Water_Occurrence", 30
    )

    # --------------------------------------
    # 6. SAVE STATISTICS CSV
    # --------------------------------------

    csv_file = os.path.join(
        REPORT_DIR, "karachi_data_statistics.csv"
    )

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Dataset", "Images", "Statistics"]
        )
        writer.writeheader()
        writer.writerows(statistics)

    print("\nStatistics saved:", csv_file)

    # --------------------------------------
    # 7. SAVE STUDY AREA MAP
    # --------------------------------------

    bounds = geojson["bbox"] if "bbox" in geojson else None

    if bounds:
        center = [
            (bounds[1] + bounds[3]) / 2,
            (bounds[0] + bounds[2]) / 2
        ]
    else:
        coords = geojson["features"][0]["geometry"]["coordinates"]
        center = [24.9, 67.1]

    map_object = folium.Map(
        location=center,
        zoom_start=9,
        tiles=None
    )

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/"
            "services/World_Street_Map/MapServer/tile/"
            "{z}/{y}/{x}"
        ),
        attr="Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Street Map"
    ).add_to(map_object)

    folium.GeoJson(
        geojson,
        name="Karachi Division Boundary",
        style_function=lambda feature: {
            "color": "blue",
            "weight": 3,
            "fillColor": "blue",
            "fillOpacity": 0.08
        }
    ).add_to(map_object)

    folium.LayerControl().add_to(map_object)

    map_file = os.path.join(
        MAP_DIR, "final_karachi_division_study_area.html"
    )

    map_object.save(map_file)

    print("Study area map saved:", map_file)

    print("\n================================")
    print("DATA COLLECTION PIPELINE FINISHED")
    print("================================")
    print("Check Google Earth Engine Tasks tab.")
    print("Exports may take time to complete.")
    print("Do not treat exports as downloaded until completed.")


if __name__ == "__main__":
    main()
