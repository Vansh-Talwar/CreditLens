
from pathlib import Path
from ucimlrepo import fetch_ucirepo

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading UCI Credit Card Default Dataset...")

# Fetch official UCI dataset (ID: 350)
dataset = fetch_ucirepo(id=350)

# Extract the original complete dataset
df = dataset.data.original

# Save the downloaded data without modifying its columns
output_path = DATA_DIR / "credit_default_raw.csv"
df.to_csv(output_path, index=False)

print("\nDEBUG INFORMATION")
print("Project root:", PROJECT_ROOT)
print("Data directory:", DATA_DIR)
print("Output path:", output_path)
print("File exists:", output_path.exists())
print("File size:", output_path.stat().st_size if output_path.exists() else "Missing")

print("\nDownload successful!")
print(f"Saved to: {output_path}")

# Initial inspection
print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nTarget information:")
print("Official target columns:", dataset.data.targets.columns.tolist())

print("\nTarget distribution:")
print(dataset.data.targets.value_counts())

print("\nDataset successfully saved.")
