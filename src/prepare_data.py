
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "credit_default_raw.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load raw dataset
df = pd.read_csv(DATA_PATH)


# Rename original UCI columns
column_mapping = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
}

for i in range(12, 18):
    column_mapping[f"X{i}"] = f"BILL_AMT{i - 11}"

for i in range(18, 24):
    column_mapping[f"X{i}"] = f"PAY_AMT{i - 17}"

column_mapping["Y"] = "DEFAULT"

df = df.rename(columns=column_mapping)


# Remove identifier: it is not a predictive feature
df = df.drop(columns=["ID"])


# Separate features and target
X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]


# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Second split: 15% validation, 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# Save features and targets together
train = X_train.copy()
train["DEFAULT"] = y_train

validation = X_val.copy()
validation["DEFAULT"] = y_val

test = X_test.copy()
test["DEFAULT"] = y_test

train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)


# Verify splits
print("========== DATA SPLITTING COMPLETE ==========")

for name, dataset in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test),
]:
    print(f"\n{name} SET")
    print("Shape:", dataset.shape)
    print("Default distribution:")
    print(dataset["DEFAULT"].value_counts())
    print("Default percentage:", round(dataset["DEFAULT"].mean() * 100, 2), "%")

print("\nSaved files in:", OUTPUT_DIR)
print("\nFeature count:", X_train.shape[1])
print("Identifier ID excluded: Yes")
