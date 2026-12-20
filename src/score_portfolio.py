
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "test.csv"

MODEL_PATH = ROOT / "models" / "decision_tree_regularized_tuned.joblib"

OUTPUT_PATH = ROOT / "results" / "portfolio_scored.csv"

THRESHOLD = 0.12840466926070038


# --------------------------------------------------
# 2. Load data and model
# --------------------------------------------------

print("Loading portfolio dataset...")
portfolio = pd.read_csv(DATA_PATH)

print("Loading Decision Tree model...")
model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 3. Separate predictors and actual outcomes
# --------------------------------------------------

X = portfolio.drop(columns=["DEFAULT"])
y_actual = portfolio["DEFAULT"].copy()

print("Portfolio observations:", len(X))
print("Input features:", X.shape[1])


# --------------------------------------------------
# 4. Generate Decision Tree scores
# --------------------------------------------------

print("Scoring portfolio...")

scores = model.predict_proba(X)[:, 1]

if not np.isfinite(scores).all():
    raise ValueError("Non-finite scores detected.")

if ((scores < 0) | (scores > 1)).any():
    raise ValueError("Invalid score values detected.")


# --------------------------------------------------
# 5. Create portfolio results
# --------------------------------------------------

scored_portfolio = X.copy()

scored_portfolio["Actual Default"] = y_actual

scored_portfolio["Predicted Default Score"] = scores

scored_portfolio["Predicted Default"] = (
    scores >= THRESHOLD
).astype(int)

scored_portfolio["Risk Band"] = pd.cut(
    scores,
    bins=[-np.inf, 0.5 * THRESHOLD, THRESHOLD, np.inf],
    labels=["Low Risk", "Moderate Risk", "High Risk"],
    right=False
)


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

scored_portfolio.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 7. Print summary
# --------------------------------------------------

print("\nPORTFOLIO SCORING COMPLETED")

print("Total customers:", len(scored_portfolio))

print(
    "Average Regularized Decision Tree score:",
    f"{scores.mean():.2%}"
)

print("\nRisk band distribution:")

print(
    scored_portfolio["Risk Band"]
    .value_counts()
    .reindex(["Low Risk", "Moderate Risk", "High Risk"])
)

print("\nActual default distribution:")

print(y_actual.value_counts())

print("\nSaved portfolio:", OUTPUT_PATH)
