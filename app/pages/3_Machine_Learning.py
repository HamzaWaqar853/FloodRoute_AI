"""Page 3 - Machine Learning."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.ui import metric_card, page_header, section_bar
from utils.data_access import (
    image_path,
    load_feature_importance,
    load_model_comparison,
    load_permutation_importance,
    load_shap_importance,
)

st.set_page_config(page_title="Machine Learning", page_icon="🤖", layout="wide")
page_header(
    "Machine Learning",
    "Four-model comparison with spatially aware validation",
)

comparison = load_model_comparison()

section_bar("Model comparison")
st.dataframe(comparison.style.format(precision=4), use_container_width=True)

best = comparison.iloc[0]
c1, c2, c3, c4 = st.columns(4)
metric_card("Best model", best["Model"], "by PR-AUC")
metric_card("PR-AUC", f"{best['PR_AUC']:.4f}")
metric_card("ROC-AUC", f"{best['ROC_AUC']:.4f}")
metric_card("Recall", f"{best['Recall']:.4f}")

section_bar("Metric comparison")
metric_choice = st.multiselect(
    "Metrics", ["Accuracy", "Precision", "Recall", "F1_Score", "PR_AUC", "ROC_AUC"],
    default=["Precision", "Recall", "F1_Score", "PR_AUC"],
)
if metric_choice:
    long = comparison.melt(id_vars="Model", value_vars=metric_choice,
                           var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group",
                 title="Model performance across metrics")
    fig.update_layout(yaxis_range=[0, 1], height=420)
    st.plotly_chart(fig, use_container_width=True)

section_bar("Best model error and importance")
left, right = st.columns(2)
cm = image_path("best_model_confusion_matrix.png")
if left.button("Show confusion matrix", key="cm"):
    st.session_state["cm"] = True
if cm and st.session_state.get("cm"):
    left.image(str(cm), use_container_width=True)

fi = image_path("feature_importance.png")
if right.button("Show tree feature importance", key="fi"):
    st.session_state["fi"] = True
if fi and st.session_state.get("fi"):
    right.image(str(fi), use_container_width=True)

section_bar("Explainable AI")
imp = load_feature_importance()
perm = load_permutation_importance()
shap = load_shap_importance()

tab1, tab2, tab3 = st.tabs(["Tree importance", "Permutation (best model)", "SHAP (Extra Trees)"])
with tab1:
    st.dataframe(imp.style.format(precision=4), use_container_width=True)
with tab2:
    st.dataframe(perm.style.format(precision=4), use_container_width=True)
    pimg = image_path("permutation_importance.png")
    if pimg:
        st.image(str(pimg), use_container_width=True)
with tab3:
    st.dataframe(shap.style.format(precision=4), use_container_width=True)
    simg = image_path("shap_summary.png")
    if simg:
        st.image(str(simg), use_container_width=True)

with st.expander("Hyperparameter tuning, validation, and limitations"):
    st.markdown(
        """
- **Validation:** geographically separated 3000 m spatial blocks
  (GroupShuffleSplit) to reduce spatial leakage.
- **Extra Trees tuning:** grid over `n_estimators`, `max_features`,
  `min_samples_leaf`, selected by inner spatial PR-AUC.
- **Hist Gradient Boosting:** `max_iter=150`, `learning_rate=0.08`,
  `max_leaf_nodes=15`, `l2_regularization=1.0`, balanced sample weights.
- **Logistic Regression:** standardized features, balanced class weights.
- **Random Forest:** 150 trees, `max_depth=20`, balanced sub-sampling.
- **Sentinel-1 VV/VH excluded** from predictors to reduce circular validation.
- **Limitations:** class imbalance, spatial extrapolation, and event-occurrence
  labels mean these metrics apply only to the observed 2022 sample. Feature
  importance is associational, not causal.
"""
    )