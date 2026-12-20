
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
    classification_report
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data" / "processed" / "test.csv"
MODEL_DIR = ROOT / "models"
ARCHIVE_DIR = ROOT / "archive" / "old_models"
RESULTS_DIR = ROOT / "results"

TARGET = "DEFAULT"

FN_COST = 5
FP_COST = 1

MODELS = [
    {
        "name": "Gaussian Naive Bayes",
        "path": MODEL_DIR / "gaussian_nb_tuned.joblib",
        "threshold": 9.256503390643526e-25
    },
    {
        "name": "Decision Tree",
        "path": MODEL_DIR / "decision_tree_tuned.joblib",
        "threshold": 0.2777937468152657
    },
    {
        "name": "Regularized Decision Tree",
        "path": MODEL_DIR / "decision_tree_regularized_tuned.joblib",
        "threshold": 0.12840466926070038
    },
    {
        "name": "KNN",
        "path": MODEL_DIR / "knn_tuned.joblib",
        "threshold": 0.1794409379980537
    },
    {
        "name": "Original XGBoost + Sigmoid (Historical Benchmark)",
        "path": ARCHIVE_DIR / "xgboost_sigmoid_calibrated.joblib",
        "threshold": 0.1618371074918008
    }
]


# --------------------------------------------------
# 2. Load final test data
# Note: This split was also used during an earlier project iteration.
# Current model selection and threshold optimisation use validation data.
# --------------------------------------------------

test_df = pd.read_csv(TEST_PATH)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].to_numpy()

print("Test data shape:", X_test.shape)
print("Test default rate:", round(y_test.mean(), 4))
print(f"Cost assumption: FN={FN_COST}, FP={FP_COST}")


# --------------------------------------------------
# 3. Evaluate each model
# --------------------------------------------------

all_metrics = []

for config in MODELS:

    model_name = config["name"]
    model_path = config["path"]
    threshold = config["threshold"]

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    if not model_path.exists():
        print("Model file not found. Skipping:", model_path)
        continue

    model = joblib.load(model_path)

    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    metrics = {
        "Model": model_name,
        "Threshold": threshold,
        "PR_AUC": average_precision_score(y_test, scores),
        "ROC_AUC": roc_auc_score(y_test, scores),
        "Brier_Score": brier_score_loss(y_test, scores),
        "Log_Loss": log_loss(y_test, scores),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Total_Cost": total_cost,
        "Cost_per_customer": total_cost / len(y_test)
    }

    all_metrics.append(metrics)

    for metric, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:.5f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(np.array([[tn, fp], [fn, tp]]))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Non-default", "Default"],
        zero_division=0
    ))


# --------------------------------------------------
# 4. Save comparison
# --------------------------------------------------

if not all_metrics:
    raise RuntimeError("No models were successfully evaluated.")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

metrics_df = pd.DataFrame(all_metrics)

output_path = RESULTS_DIR / "final_test_evaluation.csv"

metrics_df.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("FINAL TEST SET COMPARISON")
print("=" * 70)

columns = [
    "Model",
    "PR_AUC",
    "ROC_AUC",
    "Precision",
    "Recall",
    "F1",
    "Total_Cost"
]

print(metrics_df[columns].to_string(index=False))

print("\nResults saved to:", output_path)
