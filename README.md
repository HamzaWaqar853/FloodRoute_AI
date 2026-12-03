# FloodRoute AI

**AI-Powered Urban Flood Risk Mapping and Emergency Route Optimization Using Machine Learning and Geospatial Intelligence**

FloodRoute AI is an academic research and decision-support system that analyzes urban flood
susceptibility in **Karachi Division, Pakistan**. It combines satellite imagery, rainfall,
elevation, land cover, historical flood observations, OpenStreetMap road networks, and GIS analysis
to:

- identify areas with relatively higher modeled flood susceptibility,
- generate flood probability and relative-risk maps,
- identify roads exposed to higher modeled flood risk,
- compare normal shortest routes with flood-risk-penalized routes,
- present all results through an interactive web-based GIS dashboard.

> This is a research and decision-support prototype, **not** a certified emergency navigation
> system and **not** a live flood forecast.

---

## Features

- Reproducible 100 m multi-source feature stack (EPSG:32642).
- Four machine-learning classifiers with spatially aware validation.
- Flood probability and relative-risk rasters and maps.
- Road flood exposure from cached OpenStreetMap data (GeoPackage + GraphML).
- Shortest vs. risk-aware emergency route comparison.
- Explainable AI: tree importance, permutation importance, and SHAP.
- Interactive multi-page Streamlit dashboard (folium + pydeck).
- IEEE-style research paper (PDF + editable Markdown) and academic presentation (PPTX).

---

## Architecture

```
Data collection (GEE / OSM)
        ↓
Preprocessing (100 m grid, EPSG:32642, alignment)
        ↓
Event labels (flood / no-flood / unobserved)
        ↓
Feature engineering (one-hot land cover)
        ↓
ML training (4 models, spatial CV)  →  models/*.joblib
        ↓
Probability & relative-risk maps  →  data/processed/*.tif
        ↓
Road exposure (OSM graph)  →  *.gpkg, *.graphml
        ↓
Route optimization (shortest vs risk)  →  outputs/routes/*
        ↓
Streamlit dashboard + reports + paper + presentation
```

---

## Folder structure

```
FLOODROUTE_AI/
├── app/
│   ├── Home.py                # Streamlit entry (Overview)
│   ├── pages/                 # 6 dashboard pages
│   ├── components/            # UI styling helpers
│   └── utils/                 # cached data access
├── data/
│   ├── raw/
│   └── processed/             # aligned rasters, GeoPackage, GraphML
├── models/                    # trained .joblib models
├── notebooks/
├── src/                       # data processing, ML, roads, routing, reporting
├── outputs/
│   ├── maps/                  # PNG maps
│   ├── graphs/                # PNG charts
│   └── routes/                # route scenarios (GeoJSON/JSON)
├── reports/                   # CSV/TXT reports, paper, presentation
├── cache/                     # cached OSM JSON
├── tests/                     # pytest suite
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset sources

| Source | Dataset | Use |
|---|---|---|
| Sentinel-1 SAR | `COPERNICUS/S1_GRD` | Surface-water context (VV/VH excluded from model) |
| Rainfall | `UCSB-CHG/CHIRPS/DAILY` | Predictor |
| Elevation | `USGS/SRTMGL1_003` | Elevation & slope |
| Land cover | `GOOGLE/DYNAMICWORLD/V1` | Predictor |
| Surface water | `JRC/GSW1_4/GlobalSurfaceWater` | Water occurrence |
| Historical floods | TU Wien (`zvvmh-nan78`) | Event-occurrence labels |
| Roads | OpenStreetMap (cached) | Exposure & routing |

Study period: July–August 2022. Grid: 929 × 998 at 100 m, EPSG:32642.

---

## Installation

```powershell
# From D:\FLOODROUTE_AI
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

A virtual environment already exists at `D:\FLOODROUTE_AI\venv` (Python 3.13).
Run all commands with `.\venv\Scripts\python.exe` (no activation required).

---

## Execution

```powershell
# Preprocessing + labels (already run; outputs exist)
.\venv\Scripts\python.exe src\preprocess_eda.py
.\venv\Scripts\python.exe src\build_flood_event_labels.py

# Train the four models
.\venv\Scripts\python.exe src\train_flood_models.py

# Generate probability & relative-risk maps
.\venv\Scripts\python.exe src\predict_flood_risk_map.py

# Road flood exposure (uses cached OSM JSON in cache/)
.\venv\Scripts\python.exe src\road_flood_exposure.py

# Emergency route optimization
.\venv\Scripts\python.exe src\route_optimization.py

# Explainable AI (permutation + SHAP)
.\venv\Scripts\python.exe src\explainable_ai.py

# Research paper (PDF + Markdown) and presentation (PPTX)
.\venv\Scripts\python.exe src\generate_paper.py
.\venv\Scripts\python.exe src\generate_presentation.py

# Run the test suite
.\venv\Scripts\python.exe -m pytest tests -q
```

### Dashboard

```powershell
.\venv\Scripts\python.exe -m streamlit run app\Home.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Outputs

| Path | Description |
|---|---|
| `data/processed/karachi_flood_probability_2022.tif` | Flood probability raster |
| `data/processed/karachi_relative_flood_risk_2022.tif` | Relative-risk classes |
| `data/processed/karachi_road_flood_exposure.gpkg` | Road exposure (all segments) |
| `data/processed/karachi_road_network.graphml` | Routable road graph |
| `models/*.joblib` | Trained models + best model |
| `reports/ml_model_comparison.csv` | Model metrics |
| `reports/feature_importance.csv`, `permutation_importance.csv`, `shap_feature_importance.csv` | Explainability |
| `reports/road_flood_exposure_report.txt`, `route_optimization_report.txt` | Analysis reports |
| `outputs/maps/*.png`, `outputs/graphs/*.png` | Maps and charts |
| `reports/FloodRoute_AI_Research_Paper.pdf` / `.md` | Research paper |
| `reports/FloodRoute_AI_Presentation.pptx` | Presentation |

---

## Research methodology

1. Align Sentinel-1, CHIRPS, SRTM, Dynamic World, and JRC GSW to a 100 m EPSG:32642 grid.
2. Derive historical flood-event labels from Sentinel-1-derived masks.
3. Engineer predictors (rainfall, elevation, slope, land cover, water occurrence); exclude VV/VH.
4. Train Logistic Regression, Random Forest, Extra Trees, and Hist Gradient Boosting with
   geographically separated 3000 m spatial blocks.
5. Predict flood probability and derive relative-risk quartiles.
6. Reconstruct OSM roads, sample flood probability, and classify road exposure.
7. Solve shortest and risk-penalized routes with Dijkstra on the road graph.
8. Explain the model with permutation importance and SHAP.

### Model results (spatial holdout)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Hist Gradient Boosting | 0.9372 | 0.1357 | 0.5653 | 0.2188 | 0.2264 | 0.8532 |
| Extra Trees | 0.9804 | 0.2614 | 0.1419 | 0.1839 | 0.1628 | 0.7844 |
| Random Forest | 0.9777 | 0.2340 | 0.1892 | 0.2092 | 0.1587 | 0.8011 |
| Logistic Regression | 0.8315 | 0.0520 | 0.5698 | 0.0953 | 0.0708 | 0.7153 |

Best model by PR-AUC: **Hist Gradient Boosting**.

---

## Limitations

- Probabilities are model estimates of the **2022 event labels**, not forecasts of future flooding.
- Class 0 means flood was **not detected** in available observations, not confirmed dry ground.
- Predictions outside label coverage are spatial extrapolations.
- Relative-risk classes are spatial quartiles, not calibrated absolute danger thresholds.
- Road risk is a model-derived heuristic, not a verified closure or water-depth measurement.
- Routing is a research prototype; no live traffic, closures, or real travel times are used.

---

## License / citation

Academic project. Cite the data and method sources listed in
`reports/FloodRoute_AI_Research_Paper.md`. OpenStreetMap data is © OpenStreetMap contributors (ODbL).