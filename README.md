<div align="center">

# 🌊 FloodRoute AI

### AI-Powered Urban Flood Risk Mapping & Emergency Route Optimization
**Machine Learning + Geospatial Intelligence for Karachi, Pakistan**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
  <img alt="Status" src="https://img.shields.io/badge/Status-Research%20Prototype-orange">
</p>

**An academic research & decision-support prototype — not a live flood forecast.**

</div>

---

## 📌 Overview

**FloodRoute AI** is an integrated geospatial and machine-learning system that turns open satellite, rainfall, elevation, land-cover, historical flood, and crowd-sourced road data into:

- 🗺️ **Flood probability & relative-risk maps** for Karachi Division
- 🛣️ **Road-segment flood exposure** across 242,829 OSM segments
- 🚑 **Risk-aware emergency routes** vs. conventional shortest paths
- 📊 An **interactive GIS dashboard** with explainable AI

> ⚠️ Probabilities are model estimates of **2022 event labels**, not forecasts. Routes are **modeled alternatives**, not guaranteed safe paths.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🛰️ Multi-source stack | Sentinel-1, CHIRPS, SRTM, Dynamic World, JRC GSW fused on a 100 m grid |
| 🤖 4 ML classifiers | Logistic Regression, Random Forest, Extra Trees, Hist Gradient Boosting |
| 🧠 Explainable AI | Tree importance, permutation importance & SHAP |
| 🗺️ Risk mapping | Flood probability + relative-risk quartile rasters |
| 🛣️ Road exposure | 242,829 OSM segments scored for flood risk |
| 🚑 Route optimization | Shortest vs. risk-penalized Dijkstra routing |
| 📊 Dashboard | Multi-page Streamlit GIS app (folium + pydeck) |
| 📄 Research paper | IEEE-style PDF + editable Markdown |

---

## 🖼️ Screenshots

<div align="center">

| Flood Probability Map | Relative Flood Risk |
|:---:|:---:|
| <img src="outputs/maps/karachi_flood_probability_map.png" width="420"> | <img src="outputs/maps/karachi_relative_flood_risk_map.png" width="420"> |

| Road Flood Exposure | Route Optimization |
|:---:|:---:|
| <img src="outputs/maps/karachi_road_flood_exposure.png" width="420"> | <img src="outputs/maps/emergency_route_comparison.png" width="420"> |

</div>

---

## 🏗️ Architecture

```
Data collection (GEE / OSM)
        ↓
Preprocessing (100 m grid, EPSG:32642, alignment)
        ↓
Event labels (flood / no-flood / unobserved)
        ↓
Feature engineering (one-hot land cover)
        ↓
ML training (4 models, spatial CV)        →  models/*.joblib
        ↓
Probability & relative-risk maps          →  data/processed/*.tif
        ↓
Road exposure (OSM graph)                 →  *.gpkg, *.graphml
        ↓
Route optimization (shortest vs risk)     →  outputs/routes/*
        ↓
Streamlit dashboard + reports + paper + presentation
```

---

## 📂 Project Structure

```
FLOODROUTE_AI/
├── app/                # Streamlit dashboard (Home + 6 pages)
├── data/
│   ├── raw/            # Raw satellite / raster inputs (see Releases)
│   └── processed/      # Aligned rasters, GeoPackage, GraphML (see Releases)
├── models/             # Trained .joblib models
├── notebooks/          # Exploration notebooks
├── src/                # Data processing, ML, roads, routing, reporting
├── outputs/
│   ├── maps/           # PNG maps
│   ├── graphs/         # PNG charts
│   └── routes/         # Route scenarios (GeoJSON/JSON)
├── reports/            # CSV/TXT reports, paper, presentation
├── tests/              # pytest suite
├── requirements.txt
└── README.md
```

> 📦 **Large data files** (`data/raw`, `data/processed`) are hosted on the [**Releases**](https://github.com/HamzaWaqar853/FloodRoute_AI/releases) page due to GitHub's 100 MB file limit.

---

## 📊 Dataset Sources

| Source | Dataset | Use |
|---|---|---|
| 🛰️ Sentinel-1 SAR | `COPERNICUS/S1_GRD` | Surface-water context |
| 🌧️ Rainfall | `UCSB-CHG/CHIRPS/DAILY` | Predictor |
| ⛰️ Elevation | `USGS/SRTMGL1_003` | Elevation & slope |
| 🌆 Land cover | `GOOGLE/DYNAMICWORLD/V1` | Predictor |
| 💧 Surface water | `JRC/GSW1_4/GlobalSurfaceWater` | Water occurrence |
| 🌊 Historical floods | TU Wien (`zvvmh-nan78`) | Event labels |
| 🛣️ Roads | OpenStreetMap (cached) | Exposure & routing |

**Study period:** July–August 2022 · **Grid:** 929 × 998 @ 100 m · **EPSG:32642**

---

## 🚀 Installation

```powershell
# From D:\FLOODROUTE_AI
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

A virtual environment already exists at `D:\FLOODROUTE_AI\venv` (Python 3.13). Run all commands with `.\venv\Scripts\python.exe` (no activation required).

---

## ▶️ Usage

```powershell
# Preprocessing + labels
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

### 🖥️ Dashboard

```powershell
.\venv\Scripts\python.exe -m streamlit run app\Home.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## 📈 Model Results (Spatial Holdout)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Hist Gradient Boosting** ⭐ | 0.9372 | 0.1357 | 0.5653 | 0.2188 | **0.2264** | **0.8532** |
| Extra Trees | 0.9804 | 0.2614 | 0.1419 | 0.1839 | 0.1628 | 0.7844 |
| Random Forest | 0.9777 | 0.2340 | 0.1892 | 0.2092 | 0.1587 | 0.8011 |
| Logistic Regression | 0.8315 | 0.0520 | 0.5698 | 0.0953 | 0.0708 | 0.7153 |

**Best model by PR-AUC:** Hist Gradient Boosting

---

## 📦 Outputs

| Path | Description |
|---|---|
| `data/processed/karachi_flood_probability_2022.tif` | Flood probability raster |
| `data/processed/karachi_relative_flood_risk_2022.tif` | Relative-risk classes |
| `data/processed/karachi_road_flood_exposure.gpkg` | Road exposure (all segments) |
| `data/processed/karachi_road_network.graphml` | Routable road graph |
| `models/*.joblib` | Trained models + best model |
| `reports/ml_model_comparison.csv` | Model metrics |
| `reports/*importance.csv` | Explainability |
| `reports/FloodRoute_AI_Research_Paper.pdf` / `.md` | Research paper |
| `reports/FloodRoute_AI_Presentation.pptx` | Academic presentation |

---

## ⚠️ Limitations

- Probabilities are model estimates of the **2022 event labels**, not forecasts of future flooding.
- Class 0 means flood was **not detected** in available observations, not confirmed dry ground.
- Predictions outside label coverage are spatial extrapolations.
- Relative-risk classes are spatial quartiles, not calibrated absolute danger thresholds.
- Road risk is a model-derived heuristic, not a verified closure or water-depth measurement.
- Routing is a research prototype; no live traffic, closures, or real travel times are used.

---

## 🔮 Future Work

- More flood events and independent ground validation
- Calibrated thresholds and uncertainty quantification
- Live/forecast rainfall and traffic integration
- Time-dependent and multi-modal routing

---

## 📜 License & Citation

Released under the **MIT License** — see [LICENSE](LICENSE).

Cite the data and method sources listed in [`reports/FloodRoute_AI_Research_Paper.md`](reports/FloodRoute_AI_Research_Paper.md). OpenStreetMap data is © OpenStreetMap contributors (ODbL).

---

<div align="center">

**Built with** 🛰️ Google Earth Engine · 🐍 Python · 🤍 scikit-learn · 🗺️ GeoPandas · 📊 Streamlit

### ⭐ Star this repo if you find it useful!

</div>