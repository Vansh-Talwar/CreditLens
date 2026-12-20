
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
    confusion_matrix
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_PATH = ROOT / "data" / "processed" / "validation.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

TARGET = "DEFAULT"

FN_COST = 5
FP_COST = 1

MODEL_NAMES = [
    "gaussian_nb_tuned",
    "decision_tree_tuned",
    "decision_tree_regularized_tuned",
    "knn_tuned"
]


# --------------------------------------------------
# 2. Load validation data
# --------------------------------------------------

validation_df = pd.read_csv(VALIDATION_PATH)

X_val = validation_df.drop(columns=[TARGET])
y_val = validation_df[TARGET].to_numpy()

print("Validation shape:", X_val.shape)
print("Validation default rate:", round(y_val.mean(), 4))
print(f"Cost assumption: FN={FN_COST}, FP={FP_COST}")


# --------------------------------------------------
# 3. Threshold evaluation
# --------------------------------------------------

def evaluate_threshold(y_true, scores, threshold):

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    return {
        "threshold": float(threshold),
        "cost": int(total_cost),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else 0
    }


# --------------------------------------------------
# 4. Evaluate all three models
# --------------------------------------------------

summary = []

for model_name in MODEL_NAMES:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_path = MODEL_DIR / f"{model_name}.joblib"
    model = joblib.load(model_path)

    scores = model.predict_proba(X_val)[:, 1]

    pr_auc = average_precision_score(y_val, scores)
    roc_auc = roc_auc_score(y_val, scores)

    # Reference threshold
    default_result = evaluate_threshold(
        y_val, scores, 0.5
    )

    # Search distinct validation scores
    thresholds = np.unique(
        np.concatenate(([0.0], scores, [1.0]))
    )

    threshold_results = [
        evaluate_threshold(y_val, scores, threshold)
        for threshold in thresholds
    ]

    # Minimum cost; ties prefer fewer positive predictions
    best_result = min(
        threshold_results,
        key=lambda result: (
            result["cost"],
            result["TP"] + result["FP"]
        )
    )

    summary.append({
        "model": model_name,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,

        "threshold_0.5_cost": default_result["cost"],
        "threshold_0.5_FP": default_result["FP"],
        "threshold_0.5_FN": default_result["FN"],

        "optimal_threshold": best_result["threshold"],
        "minimum_cost": best_result["cost"],
        "optimal_TN": best_result["TN"],
        "optimal_FP": best_result["FP"],
        "optimal_FN": best_result["FN"],
        "optimal_TP": best_result["TP"],
        "optimal_precision": best_result["precision"],
        "optimal_recall": best_result["recall"],
        "optimal_F1": best_result["F1"],
        "optimal_specificity": best_result["specificity"]
    })

    print("PR-AUC:", round(pr_auc, 5))
    print("ROC-AUC:", round(roc_auc, 5))

    print("\nAt threshold 0.5:")
    print(default_result)

    print("\nMinimum-cost threshold:")
    print(best_result)


# --------------------------------------------------
# 5. Save comparison
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    by=["minimum_cost", "PR_AUC"],
    ascending=[True, False]
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULTS_DIR / "threshold_optimization.csv"

summary_df.to_csv(output_path, index=False)

print("\n" + "=" * 75)
print("COST-SENSITIVE THRESHOLD COMPARISON")
print("=" * 75)

columns_to_show = [
    "model",
    "PR_AUC",
    "optimal_threshold",
    "minimum_cost",
    "optimal_FP",
    "optimal_FN",
    "optimal_precision",
    "optimal_recall",
    "optimal_F1"
]

print(summary_df[columns_to_show].to_string(index=False))

print("\nSaved comparison:", output_path)
