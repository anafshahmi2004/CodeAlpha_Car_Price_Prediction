
"""
Premium Streamlit App: Used Vehicle Price Predictor

Run:
    streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

import car_features as cf  # Required for joblib pipeline loading

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoValue | Vehicle Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_bundle():
    return joblib.load("car_price_model.joblib")


bundle = load_bundle()
pipeline = bundle["pipeline"]
meta = bundle["metadata"]


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

/* Hide default Streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main container */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #172554, #1e40af, #2563eb);
    padding: 40px;
    border-radius: 22px;
    margin-bottom: 30px;
    border: 1px solid rgba(255,255,255,0.1);
}

.hero-tag {
    color: #bfdbfe;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #dbeafe;
    font-size: 15px;
    margin-bottom: 0;
}

/* Section headings */
.section-heading {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 700;
    margin: 15px 0 5px 0;
}

.section-description {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Input cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #131e32;
    border: 1px solid #263650;
    border-radius: 16px;
    padding: 20px;
}

/* Labels */
label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

/* Input fields */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #1e293b !important;
    color: white !important;
    border-radius: 9px !important;
}

/* Primary button */
.stButton button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border: none;
    border-radius: 10px;
    height: 52px;
    font-size: 16px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton button:hover {
    background: linear-gradient(90deg, #1d4ed8, #2563eb);
    border: none;
    transform: translateY(-2px);
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #123b35, #14532d);
    border: 1px solid #22c55e;
    border-radius: 18px;
    padding: 30px;
    margin-top: 25px;
    text-align: center;
}

.result-label {
    color: #bbf7d0;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.result-price {
    color: #ffffff;
    font-size: 40px;
    font-weight: 800;
    margin: 12px 0;
}

.result-sub {
    color: #bbf7d0;
    font-size: 14px;
}

/* Metric cards */
.metric-card {
    background: #131e32;
    border: 1px solid #263650;
    padding: 20px;
    border-radius: 14px;
    text-align: center;
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
}

.metric-value {
    color: #60a5fa;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    margin-top: 45px;
    padding: 20px;
    border-top: 1px solid #263650;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">SMART AUTOMOTIVE TECHNOLOGY</div>
    <h1>🚘 AutoValue</h1>
    <p>
        Discover what your vehicle is worth.
        Get an estimated resale price using machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.markdown('<div class="section-heading">Model Performance</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">'
    'Performance metrics from the trained prediction model.'
    '</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">MODEL</div>
        <div class="metric-value" style="font-size:19px">
            {meta['model_name']}
        </div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TEST R² SCORE</div>
        <div class="metric-value">
            {meta['test_metrics']['R2']:.2f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">AVERAGE ERROR</div>
        <div class="metric-value">
            ₹{meta['test_metrics']['MAE (lakhs)']:.2f} L
        </div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# VEHICLE INPUT SECTION
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="section-heading">Vehicle Information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Enter the details below to estimate your vehicle resale value.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("vehicle_prediction_form"):

    # Vehicle details
    st.markdown("### 🚗 Basic Details")

    col1, col2 = st.columns(2)

    with col1:
        car_name = st.selectbox(
            "Vehicle Model",
            meta["known_car_names"],
            index=(
                meta["known_car_names"].index("city")
                if "city" in meta["known_car_names"] else 0
            )
        )

        year_min, year_max = meta["year_range"]

        year = st.number_input(
            "Year of Manufacture",
            min_value=int(year_min),
            max_value=2026,
            value=min(2016, int(year_max)),
            step=1
        )

        present_price = st.number_input(
            "Present Price (₹ Lakhs)",
            min_value=0.1,
            max_value=150.0,
            value=8.0,
            step=0.1,
            help="Estimated new vehicle ex-showroom price."
        )

        driven_kms = st.number_input(
            "Kilometres Driven",
            min_value=0,
            max_value=600000,
            value=30000,
            step=1000
        )

    with col2:
        fuel = st.selectbox(
            "Fuel Type",
            meta["fuel_types"],
            index=(
                meta["fuel_types"].index("Petrol")
                if "Petrol" in meta["fuel_types"] else 0
            )
        )

        seller = st.selectbox(
            "Seller Type",
            meta["seller_types"]
        )

        transmission = st.selectbox(
            "Transmission",
            meta["transmissions"],
            index=(
                meta["transmissions"].index("Manual")
                if "Manual" in meta["transmissions"] else 0
            )
        )

        owner = st.selectbox(
            "Previous Owners",
            [0, 1, 2, 3],
            help="0 = First owner"
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "⚡  Predict Vehicle Price",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    row = pd.DataFrame([{
        "Car_Name": car_name,
        "Year": int(year),
        "Present_Price": float(present_price),
        "Driven_kms": int(driven_kms),
        "Fuel_Type": fuel,
        "Selling_type": seller,
        "Transmission": transmission,
        "Owner": int(owner)
    }])

    price = float(pipeline.predict(row)[0])

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">YOUR ESTIMATED RESALE VALUE</div>
        <div class="result-price">₹ {price:.2f} Lakhs</div>
        <div class="result-sub">
            Approximately ₹ {price * 100000:,.0f}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Warnings
    if year > year_max or year < year_min:
        st.warning(
            f"Year is outside the training range "
            f"({year_min}–{year_max}). Treat this estimate with caution."
        )

    if price > present_price:
        st.warning(
            "The estimated resale price exceeds the new vehicle price. "
            "Please verify your inputs."
        )

    if price < 0:
        st.warning(
            "The model returned a negative price. "
            "This is not a valid resale valuation."
        )


# --------------------------------------------------
# ABOUT MODEL
# --------------------------------------------------

st.markdown("---")

with st.expander("ℹ️ About AutoValue"):

    st.markdown("""
    ### How does it work?

    AutoValue uses a trained machine learning regression pipeline
    to estimate the resale price of used vehicles.

    **Features used:**
    - Vehicle model
    - Year of manufacture
    - Present price
    - Kilometres driven
    - Fuel type
    - Seller type
    - Transmission type
    - Previous owners

    **Limitations:**

    - Does not consider vehicle condition.
    - Does not consider accident history.
    - Does not consider location or city.
    - Does not directly consider engine size or horsepower.

    **Note:** The predicted value is an estimate, not a guaranteed
    market valuation.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <b>AutoValue</b> · Machine Learning Based Vehicle Price Prediction
    <br><br>
    Built with Python · Pandas · Scikit-learn · Streamlit
</div>
""", unsafe_allow_html=True)

