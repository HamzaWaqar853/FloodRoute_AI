"""Explainable AI for the FloodRoute AI flood model.

This module explains the trained flood model without retraining it:

- Permutation importance on a spatially held-out sample of the best model
  (Hist Gradient Boosting). Permutation importance is model-agnostic and
  measures the drop in PR-AUC when a feature is shuffled.
- SHAP values using an exact TreeExplainer on the Extra Trees model, which
  is tree-based and therefore directly supported by SHAP. Hist Gradient
  Boosting is not supported by the exact TreeExplainer, so it is explained
  with permutation importance instead.

Feature importance describes association inside this 2022 event-label
dataset. It is not a causal claim and does not establish live flood risk.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
FEATURE_FILE = ROOT / "data" / "processed" / "karachi_aligned_features_100m.tif"
LABEL_FILE = ROOT / "data" / "processed" / "karachi_flood_event_labels_100m.tif"
BEST_MODEL_FILE = ROOT / "models" / "best_flood_model.joblib"
EXTRA_TREES_FILE = ROOT / "models" / "extra_trees.joblib"
GRAPH_DIR = ROOT / "outputs" / "graphs"
REPORT_DIR = ROOT / "reports"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTOR_NAMES = [
    "Rainfall_mm",
    "Elevation_m",
    "Slope_degree",
    "Landcover_class",
    "Water_occurrence",
]


def load_holdout_sample():
    """Rebuild the predictor table and take a spatial holdout sample.

    The split mirrors the training script's spatial blocking (3000 m blocks)
    but uses a single fixed GroupShuffleSplit for reproducibility here. It is
    only used to explain the model, not to report headline metrics.
    """
    with rasterio.open(FEATURE_FILE) as src:
        raw = src.read([3, 4, 5, 6, 7]).astype(np.float32)
        nodata = src.nodata
        shape = (src.height, src.width)

    with rasterio.open(LABEL_FILE) as src:
        labels = src.read(1)

    flat_features = raw.reshape(5, -1).T
    flat_labels = labels.reshape(-1)

    valid = np.isin(flat_labels, [0, 1]) & np.all(np.isfinite(flat_features), axis=1)
    if nodata is not None:
        valid &= np.all(flat_features != nodata, axis=1)

    X_raw = flat_features[valid]
    y = flat_labels[valid].astype(np.uint8)

    df = pd.DataFrame(X_raw, columns=PREDICTOR_NAMES)
    df["Landcover_class"] = df["Landcover_class"].round().astype(int).astype(str)
    X = pd.get_dummies(df, columns=["Landcover_class"], dtype=float)

    rows, cols = np.indices(shape)
    row_groups = (rows // 30).reshape(-1)
    col_groups = (cols // 30).reshape(-1)
    all_groups = row_groups.astype(np.int64) * 1000 + col_groups.astype(np.int64)
    groups = all_groups[valid]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, test_idx = next(splitter.split(X, y, groups))

    # Cap the explanation sample so permutation importance stays fast.
    max_sample = 8000
    if len(test_idx) > max_sample:
        rng = np.random.default_rng(42)
        test_idx = rng.choice(test_idx, size=max_sample, replace=False)

    return X.iloc[test_idx], y[test_idx]


def permutation_importance_report(X_sample, y_sample, feature_columns, model):
    print("Computing permutation importance (best model)...")
    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance_Mean": result.importances_mean,
            "Importance_Std": result.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)
    table.to_csv(REPORT_DIR / "permutation_importance.csv", index=False)

    top = table.head(15).sort_values("Importance_Mean")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["Feature"], top["Importance_Mean"], xerr=top["Importance_Std"])
    ax.set_title("Permutation Importance - Best Model (Hist Gradient Boosting)")
    ax.set_xlabel("Mean drop in PR-AUC when shuffled")
    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "permutation_importance.png", dpi=300)
    plt.close(fig)
    return table


def shap_report(X_sample, feature_columns):
    print("Computing SHAP values (Extra Trees, exact TreeExplainer)...")
    try:
        import shap

        saved = joblib.load(EXTRA_TREES_FILE)
        model = saved["model"]
        model_columns = saved["feature_columns"]
        X = X_sample.reindex(columns=model_columns, fill_value=0)

        sample_n = min(150, len(X))
        X_explain = X.iloc[:sample_n]

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_explain)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            # (samples, features, classes) -> positive class
            shap_values = shap_values[:, :, 1]

        mean_abs = np.abs(shap_values).mean(axis=0)
        table = (
            pd.DataFrame({"Feature": model_columns, "Mean_Abs_SHAP": mean_abs})
            .sort_values("Mean_Abs_SHAP", ascending=False)
        )
        table.to_csv(REPORT_DIR / "shap_feature_importance.csv", index=False)

        top_idx = np.argsort(mean_abs)[::-1][:15]
        top = table.head(15).sort_values("Mean_Abs_SHAP")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(top["Feature"], top["Mean_Abs_SHAP"])
        ax.set_title("SHAP Mean |value| - Extra Trees")
        ax.set_xlabel("Mean absolute SHAP value")
        fig.tight_layout()
        fig.savefig(GRAPH_DIR / "shap_summary.png", dpi=300)
        plt.close(fig)
        return table, True
    except Exception as error:  # pragma: no cover - environment dependent
        print("SHAP unavailable:", error)
        return pd.DataFrame(), False


def main() -> None:
    print("=" * 65)
    print("FLOODROUTE AI - EXPLAINABLE AI")
    print("=" * 65)

    X_sample, y_sample = load_holdout_sample()
    print("Holdout explanation sample:", len(y_sample))
    print("Flood share:", round(float(y_sample.mean()) * 100, 3), "%")

    best = joblib.load(BEST_MODEL_FILE)
    best_model = best["model"]
    best_name = best.get("model_name", "best model")
    feature_columns = best["feature_columns"]

    perm_table = permutation_importance_report(
        X_sample, y_sample, feature_columns, best_model
    )
    shap_table, shap_ok = shap_report(X_sample, feature_columns)

    lines = [
        "FLOODROUTE AI - EXPLAINABLE AI REPORT",
        "=" * 55,
        "",
        f"Explained model (permutation): {best_name}",
        "Explained model (SHAP): Extra Trees (exact TreeExplainer)",
        "",
        "Permutation importance is computed on a spatial holdout sample",
        "(3000 m blocks, GroupShuffleSplit random_state=42) using the drop",
        "in PR-AUC when each feature is shuffled.",
        "",
        "SHAP uses the exact TreeExplainer on Extra Trees. Hist Gradient",
        "Boosting is not supported by the exact TreeExplainer, so it is",
        "explained with permutation importance only.",
        "",
        "Top permutation features:",
    ]
    for _, row in perm_table.head(8).iterrows():
        lines.append(f"  {row['Feature']}: {row['Importance_Mean']:.5f}")

    if shap_ok:
        lines.append("")
        lines.append("Top SHAP features (Extra Trees):")
        for _, row in shap_table.head(8).iterrows():
            lines.append(f"  {row['Feature']}: {row['Mean_Abs_SHAP']:.5f}")

    lines += [
        "",
        "Limitations:",
        "- Importance reflects association in the 2022 event-label sample,",
        "  not causation.",
        "- Permutation importance can be affected by correlated features.",
        "- SHAP values are local attributions that are aggregated here by",
        "  mean absolute value.",
        "- None of these explain live or future flood conditions.",
    ]
    (REPORT_DIR / "explainable_ai_report.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\nSaved:")
    print(" - reports/permutation_importance.csv")
    print(" - outputs/graphs/permutation_importance.png")
    if shap_ok:
        print(" - reports/shap_feature_importance.csv")
        print(" - outputs/graphs/shap_summary.png")
    print(" - reports/explainable_ai_report.txt")
    print("\nEXPLAINABLE AI COMPLETED")


if __name__ == "__main__":
    main()