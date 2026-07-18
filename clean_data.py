import pandas as pd
import numpy as np
import re

df = pd.read_csv("cardekho_raw.csv")
print("Raw shape:", df.shape)
print(df.isnull().sum())

# --- Extract brand & model from name ---
df["brand"] = df["name"].apply(lambda x: x.split()[0])
df["model"] = df["name"].apply(lambda x: " ".join(x.split()[1:3]))

# --- Clean numeric-with-unit columns ---
def to_float(x):
    if pd.isna(x):
        return np.nan
    m = re.findall(r"[\d.]+", str(x))
    return float(m[0]) if m else np.nan

df["mileage_kmpl"] = df["mileage"].apply(to_float)
df["engine_cc"] = df["engine"].apply(to_float)
df["max_power_bhp"] = df["max_power"].apply(to_float)

# torque parsing is messy/inconsistent across rows -> drop it (low, unreliable signal)
df = df.drop(columns=["mileage", "engine", "max_power", "torque"])

# --- Handle missing values ---
for col in ["mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]:
    df[col] = df[col].fillna(df[col].median())

# --- Feature engineering ---
# NOTE: this dataset's listings top out at year 2020 (it's a well-known Kaggle
# CarDekho snapshot), so we compute age relative to the dataset's own max year
# rather than today's real date -- this gives a correct/full 0-2/3-5/... age
# distribution instead of everything looking artificially "old".
REFERENCE_YEAR = df["year"].max()
df["car_age"] = REFERENCE_YEAR - df["year"]

# --- Outlier handling (IQR method) on km_driven and selling_price ---
def cap_outliers(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return series.clip(lower=lower, upper=upper)

before = df.shape[0]
df["km_driven"] = cap_outliers(df["km_driven"])
df["selling_price"] = cap_outliers(df["selling_price"])

# Drop impossible rows (e.g. price <= 0, age < 0)
df = df[(df["selling_price"] > 0) & (df["car_age"] >= 0)]
df = df.drop_duplicates()

print("Cleaned shape:", df.shape, "(removed", before - df.shape[0], "dupes/invalid)")

# Reorder columns nicely
cols = ["name", "brand", "model", "year", "car_age", "selling_price", "km_driven",
        "fuel", "seller_type", "transmission", "owner", "mileage_kmpl",
        "engine_cc", "max_power_bhp", "seats"]
df = df[cols]

df.to_csv("cardekho_cleaned.csv", index=False)
print("\nSaved cardekho_cleaned.csv")
print(df.head())
print("\nBrand counts:\n", df["brand"].value_counts().head(10))
