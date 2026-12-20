
from pathlib import Path

import joblib
import pandas as pd

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor


# --------------------------------------------------
# 1. Paths and reproducibility
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "processed" / "validation.csv"

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "DEFAULT"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = validation_df.drop(columns=[TARGET])
y_val = validation_df[TARGET]

if "ID" in X_train.columns:
    raise ValueError("ID must not be included in model features.")

if list(X_train.columns) != list(X_val.columns):
    raise ValueError("Training and validation features do not match.")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Training default rate:", round(y_train.mean(), 4))
print("Validation default rate:", round(y_val.mean(), 4))


# --------------------------------------------------
# 3. Cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# --------------------------------------------------
# 4. Define candidate models
# --------------------------------------------------

candidates = {

    "gaussian_nb": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor("gaussian_nb")),
            ("classifier", GaussianNB()),
        ]),
        "params": {
            "classifier__var_smoothing": [
                1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7,
            ],
        },
        "n_iter": 6,
    },

    "decision_tree": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor("decision_tree")),
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            )),
        ]),
        "params": {
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [3, 5, 8, 12, 16, None],
            "classifier__min_samples_split": [2, 10, 20, 50],
            "classifier__min_samples_leaf": [1, 5, 10, 20],
            "classifier__class_weight": [None, "balanced"],
        },
        "n_iter": 20,
    },

    "decision_tree_regularized": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor("decision_tree")),
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            )),
        ]),
        "params": {
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [4, 5, 6, 8, 10],
            "classifier__min_samples_split": [20, 50, 100],
            "classifier__min_samples_leaf": [20, 30, 50, 75, 100],
            "classifier__class_weight": [None, "balanced"],
        },
        "n_iter": 40,
    },


    "knn": {
        "pipeline": Pipeline([
            ("preprocessor", build_preprocessor("knn")),
            ("classifier", KNeighborsClassifier(
                n_jobs=-1,
            )),
        ]),
        "params": {
            "classifier__n_neighbors": [5, 9, 15, 21, 31],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        },
        "n_iter": 10,
    },
}


# --------------------------------------------------
# 5. Train and tune models
# --------------------------------------------------

summary = []

for model_name, config in candidates.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name.upper())
    print("=" * 65)

    search = RandomizedSearchCV(
        estimator=config["pipeline"],
        param_distributions=config["params"],
        n_iter=config["n_iter"],
        scoring="average_precision",
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        return_train_score=False,
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Validation predictions
    val_probabilities = best_model.predict_proba(X_val)[:, 1]

    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities,
    )

    val_roc_auc = roc_auc_score(
        y_val,
        val_probabilities,
    )

    # Save tuned model
    model_path = MODEL_DIR / f"{model_name}_tuned.joblib"
    joblib.dump(best_model, model_path)

    summary.append({
        "model": model_name,
        "best_cv_pr_auc": search.best_score_,
        "validation_pr_auc": val_pr_auc,
        "validation_roc_auc": val_roc_auc,
        "best_parameters": str(search.best_params_),
    })

    print("\nBest CV PR-AUC:", round(search.best_score_, 5))
    print("Validation PR-AUC:", round(val_pr_auc, 5))
    print("Validation ROC-AUC:", round(val_roc_auc, 5))
    print("Best parameters:", search.best_params_)
    print("Saved model:", model_path)


# --------------------------------------------------
# 6. Save comparison
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    by="validation_pr_auc",
    ascending=False,
)

summary_path = RESULTS_DIR / "model_comparison.csv"

summary_df.to_csv(
    summary_path,
    index=False,
)

print("\n" + "=" * 65)
print("MODEL COMPARISON COMPLETE")
print("=" * 65)

print(
    summary_df[
        [
            "model",
            "best_cv_pr_auc",
            "validation_pr_auc",
            "validation_roc_auc",
        ]
    ].to_string(index=False)
)

print("\nComparison saved to:", summary_path)
