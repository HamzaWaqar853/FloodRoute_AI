"""Page 6 - Data & Reports."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from pathlib import Path

import streamlit as st

from components.ui import metric_card, page_header, section_bar
from utils.data_access import GRAPHS, MAPS, REPORTS, ROOT, load_model_comparison

st.set_page_config(page_title="Data & Reports", page_icon="📂", layout="wide")
page_header("Data & Reports", "Dataset inventory, reports, maps, and downloads")

section_bar("Dataset inventory")
st.markdown(
    """
| Dataset | Source | Role |
|---|---|---|
| Sentinel-1 SAR | COPERNICUS/S1_GRD | Surface-water context |
| Rainfall | UCSB-CHG/CHIRPS/DAILY | Predictor |
| Elevation | USGS/SRTMGL1_003 | Predictor (elevation, slope) |
| Land cover | GOOGLE/DYNAMICWORLD/V1 | Predictor |
| Surface water | JRC/GSW1_4/GlobalSurfaceWater | Predictor |
| Historical floods | TU Wien (zvvmh-nan78) | Event labels |
| Roads | OpenStreetMap (cached) | Exposure & routing |
"""
)

section_bar("Downloadable reports")
report_files = sorted(p.name for p in REPORTS.glob("*.txt")) + sorted(p.name for p in REPORTS.glob("*.csv"))
for name in report_files:
    path = REPORTS / name
    st.download_button(
        f"Download {name}", data=path.read_bytes(), file_name=name,
        mime="text/plain" if name.endswith(".txt") else "text/csv",
    )

section_bar("Model comparison")
st.dataframe(load_model_comparison().style.format(precision=4), use_container_width=True)
st.download_button(
    "Download model comparison CSV",
    data=(REPORTS / "ml_model_comparison.csv").read_bytes(),
    file_name="ml_model_comparison.csv", mime="text/csv",
)

section_bar("Research paper & presentation")
for label, filename in [
    ("Research paper (PDF)", "FloodRoute_AI_Research_Paper.pdf"),
    ("Presentation (PPTX)", "FloodRoute_AI_Presentation.pptx"),
]:
    path = REPORTS / filename
    if path.exists():
        st.download_button(label, data=path.read_bytes(), file_name=filename)
    else:
        st.caption(f"{label}: not generated yet.")

section_bar("Map & graph gallery")
cols = st.columns(3)
images = sorted(p.name for p in MAPS.glob("*.png")) + sorted(p.name for p in GRAPHS.glob("*.png"))
for i, name in enumerate(images):
    folder = MAPS if (MAPS / name).exists() else GRAPHS
    with cols[i % 3]:
        with st.expander(name):
            st.image(str(folder / name), use_container_width=True)

st.caption(
    f"Project root: {ROOT}. All outputs are generated from real project data; "
    "no placeholder statistics are shown."
)