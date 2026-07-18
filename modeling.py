import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import joblib
import json

df = pd.read_csv("cardekho_cleaned.csv")

# Keep only brands with reasonable sample size to avoid noisy one-hot columns
top_brands = df["brand"].value_counts()
df["brand_grouped"] = df["brand"].where(df["brand"].isin(top_brands[top_brands >= 30].index), "Other")

features_num = ["car_age", "km_driven", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]
features_cat = ["brand_grouped", "fuel", "seller_type", "transmission", "owner"]
target = "selling_price"

X = df[features_num + features_cat]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocess = ColumnTransformer([
    ("num", "passthrough", features_num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat)
])

results = {}

# ---------------- Linear Regression ----------------
lin_pipe = Pipeline([
    ("prep", preprocess),
    ("model", LinearRegression())
])
lin_pipe.fit(X_train, y_train)
pred_lin = lin_pipe.predict(X_test)

results["Linear Regression"] = {
    "R2": round(r2_score(y_test, pred_lin), 4),
    "MAE": round(mean_absolute_error(y_test, pred_lin), 0),
    "RMSE": round(mean_squared_error(y_test, pred_lin) ** 0.5, 0),
}

# ---------------- XGBoost ----------------
xgb_pipe = Pipeline([
    ("prep", preprocess),
    ("model", xgb.XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    ))
])
xgb_pipe.fit(X_train, y_train)
pred_xgb = xgb_pipe.predict(X_test)

results["XGBoost"] = {
    "R2": round(r2_score(y_test, pred_xgb), 4),
    "MAE": round(mean_absolute_error(y_test, pred_xgb), 0),
    "RMSE": round(mean_squared_error(y_test, pred_xgb) ** 0.5, 0),
}

print("Model comparison:")
print(json.dumps(results, indent=2))

# ---------------- Feature importance (XGBoost) ----------------
ohe = xgb_pipe.named_steps["prep"].named_transformers_["cat"]
cat_names = ohe.get_feature_names_out(features_cat)
all_feature_names = features_num + list(cat_names)

importances = xgb_pipe.named_steps["model"].feature_importances_
fi = pd.DataFrame({"feature": all_feature_names, "importance": importances})
fi = fi.sort_values("importance", ascending=False).head(15)
print("\nTop feature importances (XGBoost):")
print(fi.to_string(index=False))

fi.to_csv("feature_importance.csv", index=False)

with open("model_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

# Save the better model (XGBoost) for the bonus Streamlit price estimator
joblib.dump(xgb_pipe, "xgb_price_model.pkl")
print("\nSaved: feature_importance.csv, model_comparison.json, xgb_price_model.pkl")
