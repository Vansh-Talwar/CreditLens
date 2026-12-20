
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "credit_default_raw.csv"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH)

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
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default.payment.next.month"
}

df.rename(columns=column_mapping, inplace=True)

TARGET = "default.payment.next.month"

# --------------------------------------------------
# 2. Basic dataset information
# --------------------------------------------------

print("\n========== DATASET OVERVIEW ==========")

print("Shape:", df.shape)

print("\nTarget distribution:")
print(df[TARGET].value_counts())

print("\nTarget percentages:")
print((df[TARGET].value_counts(normalize=True) * 100).round(2))

# --------------------------------------------------
# 3. Categorical variable distributions
# --------------------------------------------------

categorical_cols = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

print("\n========== CATEGORY DISTRIBUTIONS ==========")

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts().sort_index())

# --------------------------------------------------
# 4. Default rate by important variables
# --------------------------------------------------

print("\n========== DEFAULT RATES ==========")

for col in ["PAY_0", "EDUCATION", "MARRIAGE"]:
    rates = (
        df.groupby(col)[TARGET]
        .agg(["count", "mean"])
        .rename(columns={"mean": "default_rate"})
    )

    rates["default_rate"] *= 100

    print(f"\nDefault rate by {col}:")
    print(rates.round(2))

# --------------------------------------------------
# 5. Target distribution chart
# --------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x=TARGET)

plt.title("Credit Card Default Distribution")
plt.xlabel("Default Next Month (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "target_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 6. Credit limit distribution
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="LIMIT_BAL",
    hue=TARGET,
    bins=40,
    kde=True,
    element="step"
)

plt.title("Credit Limit Distribution by Default Status")
plt.xlabel("Credit Limit")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "credit_limit_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 7. Age distribution
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="AGE",
    hue=TARGET,
    bins=30,
    kde=True,
    element="step"
)

plt.title("Customer Age Distribution by Default Status")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "age_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 8. Default rate by repayment status
# --------------------------------------------------

plt.figure(figsize=(9, 5))

repayment_rates = (
    df.groupby("PAY_0")[TARGET]
    .mean()
    .mul(100)
    .reset_index()
)

sns.barplot(
    data=repayment_rates,
    x="PAY_0",
    y=TARGET
)

plt.title("Default Rate by Most Recent Repayment Status")
plt.xlabel("PAY_0")
plt.ylabel("Default Rate (%)")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "default_by_repayment_status.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. Correlation analysis
# --------------------------------------------------

correlation_cols = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    TARGET
]

correlation = df[correlation_cols].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Between Selected Financial Variables")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

# --------------------------------------------------
# 10. Save EDA summary
# --------------------------------------------------

summary = df.describe().T
summary.to_csv(PROJECT_ROOT / "results" / "eda_summary.csv")

print("\n========== EDA COMPLETED ==========")

print("Figures saved in:", FIGURE_DIR)
print("Summary saved in: results/eda_summary.csv")

print("\nGenerated figures:")

for file in FIGURE_DIR.glob("*.png"):
    print(file.name)
