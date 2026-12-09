"""Streamlit app: used vehicle price predictor.

Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

import car_features as cf  # noqa: F401  (needed so joblib can unpickle the pipeline)

st.set_page_config(page_title="Used Vehicle Price Predictor", page_icon="🚗", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load("car_price_model.joblib")


bundle = load_bundle()
pipeline, meta = bundle["pipeline"], bundle["metadata"]

st.title("🚗 Used Vehicle Price Predictor")
st.caption(
    "Estimate the resale price of a used car or motorcycle. "
    f"Model: **{meta['model_name']}** · test R² = {meta['test_metrics']['R2']:.2f} · "
    f"average error ≈ ₹{meta['test_metrics']['MAE (lakhs)']:.1f} lakh"
)

col1, col2 = st.columns(2)
with col1:
    car_name = st.selectbox("Vehicle model", meta["known_car_names"],
                            index=meta["known_car_names"].index("city")
                            if "city" in meta["known_car_names"] else 0)
    year_min, year_max = meta["year_range"]
    year = st.number_input("Year of manufacture", min_value=year_min, max_value=2026,
                           value=min(2016, year_max), step=1)
    present_price = st.number_input("Present (new) price, in lakhs ₹", min_value=0.1,
                                    max_value=150.0, value=8.0, step=0.1,
                                    help="Ex-showroom price of the same vehicle if bought new today.")
    driven_kms = st.number_input("Kilometres driven", min_value=0, max_value=600_000,
                                 value=30_000, step=1000)
with col2:
    fuel = st.selectbox("Fuel type", meta["fuel_types"], index=meta["fuel_types"].index("Petrol"))
    seller = st.selectbox("Seller type", meta["seller_types"])
    transmission = st.selectbox("Transmission", meta["transmissions"],
                                index=meta["transmissions"].index("Manual"))
    owner = st.selectbox("Previous owners", [0, 1, 2, 3], help="0 = first owner")

if st.button("Predict price", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Car_Name": car_name, "Year": int(year), "Present_Price": float(present_price),
        "Driven_kms": int(driven_kms), "Fuel_Type": fuel, "Selling_type": seller,
        "Transmission": transmission, "Owner": int(owner),
    }])
    price = float(pipeline.predict(row)[0])
    st.success(f"Estimated selling price: **₹{price:.2f} lakh** (≈ ₹{price * 100_000:,.0f})")

    warnings = []
    if year < year_min or year > year_max + 2:
        warnings.append(f"Year {int(year)} is outside the training range ({year_min}–{year_max}); treat with caution.")
    if price > present_price:
        warnings.append("Estimate exceeds the new price, which is unusual; check your inputs.")
    for w in warnings:
        st.warning(w)

with st.expander("About this model"):
    st.markdown(
        "- Trained on ~300 used vehicle listings (cars and motorcycles) from India.\n"
        "- Inputs: model/brand, age, new price, kilometres, fuel, seller, transmission, owners.\n"
        "- Not modelled: condition, city, accident history, engine size/horsepower.\n"
        "- Treat the result as a rough estimate, not a valuation."
    )
