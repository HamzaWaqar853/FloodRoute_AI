"""Model loading and prediction tests."""

import joblib
import numpy as np
import pandas as pd


def test_best_model_loads_and_predicts(root):
    saved = joblib.load(root / "models" / "best_flood_model.joblib")
    model = saved["model"]
    columns = saved["feature_columns"]

    row = {c: 0.0 for c in columns}
    for c in columns:
        if c == "Rainfall_mm":
            row[c] = 120.0
        elif c == "Elevation_m":
            row[c] = 8.0
        elif c == "Slope_degree":
            row[c] = 2.0
        elif c == "Water_occurrence":
            row[c] = 0.5
    X = pd.DataFrame([row])[columns]
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (1,)
    assert 0.0 <= float(proba[0]) <= 1.0


def test_all_four_models_present(root):
    for name in [
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "best_flood_model",
    ]:
        assert (root / "models" / f"{name}.joblib").exists(), name


def test_model_comparison_has_four_models(root):
    df = pd.read_csv(root / "reports" / "ml_model_comparison.csv")
    assert len(df) == 4
    assert {"Model", "PR_AUC", "ROC_AUC"}.issubset(df.columns)
    assert df["PR_AUC"].between(0, 1).all()