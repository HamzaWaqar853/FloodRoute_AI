
import os
import warnings
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# =========================================================
# 1. PATHS
# =========================================================

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_FILE = os.path.join(
    BASE, "data", "processed",
    "karachi_aligned_features_100m.tif"
)

LABEL_FILE = os.path.join(
    BASE, "data", "processed",
    "karachi_flood_event_labels_100m.tif"
)

MODEL_DIR = os.path.join(BASE, "models")
OUTPUT_DIR = os.path.join(BASE, "outputs", "graphs")
REPORT_DIR = os.path.join(BASE, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 70)
print("FLOODROUTE AI - MACHINE LEARNING TRAINING")
print("=" * 70)


# =========================================================
# 2. LOAD AND VALIDATE RASTERS
# =========================================================

print("\nSTEP 1: LOADING DATA")

with rasterio.open(FEATURE_FILE) as src:
    if src.count < 7:
        raise ValueError(
            f"Expected 7 predictor bands, found {src.count}"
        )

    # Original bands:
    # 1 VV, 2 VH, 3 Rainfall, 4 Elevation,
    # 5 Slope, 6 Landcover, 7 Water occurrence

    # Sentinel-1 VV and VH intentionally excluded.
    selected = src.read([3, 4, 5, 6, 7]).astype(np.float32)

    feature_transform = src.transform
    feature_crs = src.crs
    feature_shape = (src.height, src.width)
    feature_nodata = src.nodata

with rasterio.open(LABEL_FILE) as src:
    labels = src.read(1)

    label_transform = src.transform
    label_crs = src.crs
    label_shape = (src.height, src.width)

if feature_shape != label_shape:
    raise ValueError("Feature and label dimensions do not match.")

if feature_transform != label_transform:
    raise ValueError("Feature and label transforms do not match.")

if feature_crs != label_crs:
    raise ValueError("Feature and label CRS do not match.")

print("Feature raster:", feature_shape)
print("CRS:", feature_crs)
print("Predictors: Rainfall, Elevation, Slope, Landcover, Water occurrence")


# =========================================================
# 3. CREATE TRAINING TABLE
# =========================================================

print("\nSTEP 2: PREPARING TRAINING DATA")

flat_features = selected.reshape(5, -1).T
flat_labels = labels.reshape(-1)

valid = (
    np.isin(flat_labels, [0, 1]) &
    np.all(np.isfinite(flat_features), axis=1)
)

if feature_nodata is not None:
    valid &= np.all(flat_features != feature_nodata, axis=1)

X_raw = flat_features[valid]
y = flat_labels[valid].astype(np.uint8)

if len(np.unique(y)) != 2:
    raise ValueError("Both flood and no-flood classes are required.")

df = pd.DataFrame(
    X_raw,
    columns=[
        "Rainfall_mm",
        "Elevation_m",
        "Slope_degree",
        "Landcover_class",
        "Water_occurrence"
    ]
)

# Landcover is categorical, not a continuous measurement.
df["Landcover_class"] = (
    df["Landcover_class"].round().astype(int).astype(str)
)

# One-hot encode landcover for all models.
X = pd.get_dummies(
    df,
    columns=["Landcover_class"],
    dtype=float
)

print("Usable samples:", len(y))
print("Flood samples:", int((y == 1).sum()))
print("No-flood samples:", int((y == 0).sum()))
print("Flood percentage:", round((y == 1).mean() * 100, 3), "%")
print("Final model features:", X.shape[1])


# =========================================================
# 4. CREATE SPATIAL GROUPS
# =========================================================

print("\nSTEP 3: CREATING SPATIAL TRAIN/TEST SPLIT")

rows, cols = np.indices(feature_shape)

# 3000 metres = 30 pixels at 100m resolution.
# Nearby pixels stay in the same spatial block.
row_groups = (rows // 30).reshape(-1)
col_groups = (cols // 30).reshape(-1)

all_groups = (
    row_groups.astype(np.int64) * 1000 +
    col_groups.astype(np.int64)
)

groups = all_groups[valid]

overall_rate = float(y.mean())
best_split = None
best_score = float("inf")

# Try multiple geographically separated group splits.
for seed in range(150):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    y_train_candidate = y[train_idx]
    y_test_candidate = y[test_idx]

    if len(np.unique(y_train_candidate)) < 2:
        continue

    if len(np.unique(y_test_candidate)) < 2:
        continue

    train_flood = int((y_train_candidate == 1).sum())
    test_flood = int((y_test_candidate == 1).sum())

    if train_flood < 100 or test_flood < 20:
        continue

    test_rate = float(y_test_candidate.mean())

    # Prefer a test set whose class ratio is reasonably
    # close to the complete observed dataset.
    score = abs(test_rate - overall_rate)

    if score < best_score:
        best_score = score
        best_split = (train_idx, test_idx)

if best_split is None:
    raise RuntimeError(
        "Could not create a spatial split containing both classes. "
        "Do not switch silently to random pixel splitting. "
        "Review the spatial blocks and label distribution."
    )

train_idx, test_idx = best_split

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

groups_train = groups[train_idx]

print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))
print("Training flood pixels:", int((y_train == 1).sum()))
print("Testing flood pixels:", int((y_test == 1).sum()))
print("Training flood rate:", round(y_train.mean() * 100, 3), "%")
print("Testing flood rate:", round(y_test.mean() * 100, 3), "%")
print("Spatial block size: 3000 metres")


# =========================================================
# 5. SPATIAL HYPERPARAMETER TUNING FOR EXTRA TREES
# =========================================================

print("\nSTEP 4: EXTRA TREES HYPERPARAMETER TUNING")

inner_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

inner_train_idx, inner_val_idx = next(
    inner_splitter.split(X_train, y_train, groups_train)
)

X_inner_train = X_train.iloc[inner_train_idx]
X_inner_val = X_train.iloc[inner_val_idx]

y_inner_train = y_train[inner_train_idx]
y_inner_val = y_train[inner_val_idx]

if len(np.unique(y_inner_train)) < 2 or len(np.unique(y_inner_val)) < 2:
    raise RuntimeError(
        "Internal spatial validation split does not contain both classes."
    )

tuning_candidates = [
    {
        "n_estimators": 100,
        "max_features": "sqrt",
        "min_samples_leaf": 1
    },
    {
        "n_estimators": 100,
        "max_features": 0.8,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 150,
        "max_features": 0.8,
        "min_samples_leaf": 1
    }
]

best_params = None
best_tuning_score = -1

for i, params in enumerate(tuning_candidates, start=1):

    print(f"Testing configuration {i}: {params}")

    candidate = ExtraTreesClassifier(
        **params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    candidate.fit(X_inner_train, y_inner_train)

    val_prob = candidate.predict_proba(X_inner_val)[:, 1]

    score = average_precision_score(
        y_inner_val,
        val_prob
    )

    print("Validation PR-AUC:", round(score, 5))

    if score > best_tuning_score:
        best_tuning_score = score
        best_params = params

print("Selected Extra Trees parameters:", best_params)
print("Best internal validation PR-AUC:", round(best_tuning_score, 5))


# =========================================================
# 6. DEFINE FOUR MODELS
# =========================================================

print("\nSTEP 5: TRAINING FOUR MODELS")

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        **best_params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

results = []
trained_models = {}
reports = []

for name, model in models.items():

    print("\nTraining:", name)

    if name == "Hist Gradient Boosting":
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )
    else:
        model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.uint8)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    accuracy = accuracy_score(y_test, predictions)

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc
    })

    trained_models[name] = model

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No Flood", "Flood"],
        zero_division=0
    )

    reports.append(
        f"\n{'=' * 60}\n{name}\n{'=' * 60}\n"
        f"{report}\n"
        f"Confusion Matrix:\n"
        f"{confusion_matrix(y_test, predictions)}\n"
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))


# =========================================================
# 7. COMPARE MODELS
# =========================================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "PR_AUC", ascending=False
)

comparison_file = os.path.join(
    REPORT_DIR, "ml_model_comparison.csv"
)

results_df.to_csv(comparison_file, index=False)

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(results_df.to_string(index=False))
print("\nBest model by PR-AUC:", best_name)


# =========================================================
# 8. SAVE TRAINED MODELS
# =========================================================

for name, model in trained_models.items():

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    model_path = os.path.join(
        MODEL_DIR, safe_name + ".joblib"
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns),
            "predictor_columns": list(df.columns)
        },
        model_path
    )

best_path = os.path.join(
    MODEL_DIR, "best_flood_model.joblib"
)

joblib.dump(
    {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": list(X.columns),
        "predictor_columns": list(df.columns)
    },
    best_path
)


# =========================================================
# 9. SAVE CLASSIFICATION REPORTS
# =========================================================

report_path = os.path.join(
    REPORT_DIR, "ml_classification_reports.txt"
)

with open(report_path, "w", encoding="utf-8") as f:

    f.write("FLOODROUTE AI - MACHINE LEARNING RESULTS\n\n")

    f.write(
        "Target: Flood detected at least once in available masks.\n"
    )

    f.write(
        "Class 0 means flood was not detected in available observations; "
        "it is not independently verified absence of flooding.\n\n"
    )

    f.write(
        "Predictors: Rainfall, Elevation, Slope, Landcover, "
        "Water occurrence.\n"
    )

    f.write(
        "Sentinel-1 VV and VH excluded to reduce circular validation risk.\n"
    )

    f.write(
        "Validation: geographically separated 3000m spatial blocks.\n"
    )

    f.write(
        f"\nTraining samples: {len(train_idx)}\n"
        f"Testing samples: {len(test_idx)}\n"
    )

    f.write(
        f"\nExtra Trees tuning parameters: {best_params}\n"
        f"Internal validation PR-AUC: {best_tuning_score:.5f}\n"
    )

    f.write("\nMODEL COMPARISON\n")
    f.write(results_df.to_string(index=False))

    for report in reports:
        f.write(report)


# =========================================================
# 10. MODEL COMPARISON GRAPH
# =========================================================

plot_df = results_df.set_index("Model")[
    ["Precision", "Recall", "F1_Score", "PR_AUC"]
]

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 7)
)

ax.set_title("FloodRoute AI - Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_xlabel("Machine Learning Model")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "ml_model_comparison.png"
    ),
    dpi=300
)

plt.close()


# =========================================================
# 11. BEST MODEL CONFUSION MATRIX
# =========================================================

best_prob = best_model.predict_proba(X_test)[:, 1]
best_pred = (best_prob >= 0.5).astype(np.uint8)

cm = confusion_matrix(
    y_test,
    best_pred,
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm)

ax.set_title(f"Confusion Matrix - {best_name}")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["No Flood", "Flood"])
ax.set_yticklabels(["No Flood", "Flood"])

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center", va="center"
        )

fig.colorbar(im, ax=ax)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR, "best_model_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# =========================================================
# 12. TREE FEATURE IMPORTANCE
# =========================================================

importance_model = trained_models.get("Extra Trees")

if importance_model is not None:

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance_model.feature_importances_
    }).sort_values(
        "Importance", ascending=False
    )

    importance.to_csv(
        os.path.join(
            REPORT_DIR, "feature_importance.csv"
        ),
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    top = importance.head(15).sort_values(
        "Importance"
    )

    ax.barh(
        top["Feature"],
        top["Importance"]
    )

    ax.set_title("Extra Trees - Feature Importance")
    ax.set_xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "feature_importance.png"
        ),
        dpi=300
    )

    plt.close()


# =========================================================
# 13. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("FLOODROUTE AI - TRAINING COMPLETED")
print("=" * 70)

print("\nBest model:", best_name)
print("\nSaved models:", MODEL_DIR)
print("Comparison CSV:", comparison_file)
print("Classification report:", report_path)

print("\nGenerated graphs:")
print("- ml_model_comparison.png")
print("- best_model_confusion_matrix.png")
print("- feature_importance.png")

print("\nIMPORTANT:")
print("These results apply only to the observed 2022 event-label sample.")
print("They do not establish live flood forecasting accuracy.")
print("Independent validation is still required.")

print("\nTRAINING COMPLETED")
print("=" * 70)
