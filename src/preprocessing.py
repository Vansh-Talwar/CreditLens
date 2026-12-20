
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import issparse

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# Categorical features
CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

# Numerical features
NUMERICAL_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]


def build_preprocessor(model_type):
    """
    Build model-specific preprocessing.

    Gaussian Naive Bayes:
        One-hot encode categorical features.
        Standardise numerical features.

    Decision Tree:
        One-hot encode categorical features.
        Leave numerical features unscaled.

    KNN:
        One-hot encode categorical features.
        Standardise numerical features.
    """

    supported_models = [
        "gaussian_nb",
        "decision_tree",
        "knn",
    ]

    if model_type not in supported_models:
        raise ValueError(f"Unsupported model type: {model_type}")

    if model_type in ["gaussian_nb", "knn"]:
        numerical_transformer = StandardScaler()
    else:
        numerical_transformer = "passthrough"

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=(model_type != "gaussian_nb"),
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                numerical_transformer,
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )



if __name__ == "__main__":

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    X_train = train.drop(columns=["DEFAULT"])
    X_val = validation.drop(columns=["DEFAULT"])

    expected_features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

    assert set(X_train.columns) == set(expected_features)
    assert set(X_val.columns) == set(expected_features)
    assert "ID" not in X_train.columns

    print("========== PREPROCESSING VERIFICATION ==========")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Number of input features:", len(expected_features))

    for model_type in ["gaussian_nb", "decision_tree", "knn"]:

        preprocessor = build_preprocessor(model_type)

        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)

        print(f"\n{model_type.upper()}")
        print("Training shape:", X_train_processed.shape)
        print("Validation shape:", X_val_processed.shape)

        print("Output is sparse:", issparse(X_train_processed))

        if model_type == "gaussian_nb":
            assert not issparse(X_train_processed), "GaussianNB requires dense input."
            
        assert X_train_processed.shape[1] == X_val_processed.shape[1]

        print("Preprocessing successful.")

    print("\nAll preprocessing checks passed.")
