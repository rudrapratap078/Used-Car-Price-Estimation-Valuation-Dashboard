"""
Used Car Price Estimator - Streamlit bonus app
Run with: streamlit run streamlit_app.py

Requires: cardekho_cleaned.csv and xgb_price_model.pkl in the same folder
(both produced by clean_data.py and modeling.py).
"""
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Used Car Price Estimator", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("xgb_price_model.pkl")

@st.cache_data
def load_reference_data():
    return pd.read_csv("cardekho_cleaned.csv")

model = load_model()
df = load_reference_data()

st.title("🚗 Used Car Price Estimator")
st.caption("Predicts a fair resale price using an XGBoost model trained on 6,900+ CarDekho listings.")

top_brands = df["brand"].value_counts()
brand_options = sorted(top_brands[top_brands >= 30].index.tolist()) + ["Other"]

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", brand_options)
    car_age = st.slider("Car age (years)", 0, 20, 5)
    km_driven = st.number_input("Kilometers driven", min_value=0, max_value=400000, value=50000, step=1000)
    fuel = st.selectbox("Fuel type", sorted(df["fuel"].unique()))
    seller_type = st.selectbox("Seller type", sorted(df["seller_type"].unique()))

with col2:
    transmission = st.selectbox("Transmission", sorted(df["transmission"].unique()))
    owner = st.selectbox("Ownership", sorted(df["owner"].unique()))
    mileage_kmpl = st.slider("Mileage (kmpl)", 5.0, 35.0, 18.0)
    engine_cc = st.slider("Engine (CC)", 600, 3500, 1200)
    max_power_bhp = st.slider("Max power (bhp)", 30.0, 400.0, 80.0)

seats = st.select_slider("Seats", options=[2, 4, 5, 6, 7, 8, 9, 10], value=5)

input_df = pd.DataFrame([{
    "car_age": car_age,
    "km_driven": km_driven,
    "mileage_kmpl": mileage_kmpl,
    "engine_cc": engine_cc,
    "max_power_bhp": max_power_bhp,
    "seats": seats,
    "brand_grouped": brand,
    "fuel": fuel,
    "seller_type": seller_type,
    "transmission": transmission,
    "owner": owner,
}])

if st.button("Estimate Price", type="primary"):
    pred = model.predict(input_df)[0]
    st.metric("Estimated Selling Price", f"₹ {pred:,.0f}")
    st.caption(f"≈ ₹ {pred/100000:.2f} lakh")

    # Show comparable listings for context
    similar = df[(df["brand"] == brand) & (df["car_age"].between(car_age - 2, car_age + 2))]
    if not similar.empty:
        st.subheader("Similar listings in the dataset")
        st.dataframe(
            similar[["name", "year", "selling_price", "km_driven", "fuel", "transmission"]]
            .sort_values("selling_price")
            .head(10),
            hide_index=True
        )

st.divider()
st.caption("Model: XGBoost Regressor | Trained R² ≈ 0.92 | Dataset: CarDekho vehicle listings (Kaggle)")
