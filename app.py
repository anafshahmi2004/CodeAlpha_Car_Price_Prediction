

import datetime
import joblib
import pandas as pd
import streamlit as st

import car_features as cf  # Required for loading the model

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="AutoValue | Vehicle Valuation",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CURRENT_YEAR = datetime.date.today().year


# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

@st.cache_resource
def load_bundle():
    return joblib.load("car_price_model.joblib")


try:
    bundle = load_bundle()
    pipeline = bundle["pipeline"]
    meta = bundle["metadata"]
except Exception as e:
    st.error(f"Unable to load prediction model: {e}")
    st.stop()


# ------------------------------------------------
# CUSTOM DESIGN
# ------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #f5f7fa;
    font-family: 'DM Sans', sans-serif;
    color: #172033;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.brand {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #172033;
}

.brand span {
    color: #2563eb;
}

.nav-text {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
}

.hero {
    background: linear-gradient(110deg, #111c32, #233c65);
    border-radius: 18px;
    padding: 45px 38px;
    color: white;
    margin-top: 20px;
    margin-bottom: 30px;
}

.hero-tag {
    color: #93c5fd;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
    line-height: 1.2;
    margin: 15px 0;
}

.hero p {
    color: #cbd5e1;
    font-size: 15px;
    max-width: 580px;
    line-height: 1.7;
}

.section-title {
    font-size: 22px;
    font-weight: 800;
    color: #172033;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 20px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
}

label {
    font-weight: 600 !important;
    color: #334155 !important;
}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    background: white !important;
    border-radius: 8px !important;
}

.stButton button,
.stFormSubmitButton button {
    background: #2563eb;
    color: white;
    border-radius: 9px;
    height: 49px;
    font-weight: 700;
    border: none;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

.result-card {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 16px;
    padding: 28px;
    margin-top: 20px;
}

.result-label {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.2px;
}

.result-price {
    font-size: 38px;
    font-weight: 800;
    color: #166534;
    margin: 10px 0;
}

.result-description {
    color: #64748b;
    font-size: 13px;
}

.metric-box {
    background: white;
    padding: 18px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

.metric-label {
    font-size: 11px;
    font-weight: 700;
    color: #64748b;
}

.metric-value {
    font-size: 22px;
    font-weight: 800;
    color: #1e40af;
    margin-top: 8px;
}

.footer {
    border-top: 1px solid #e2e8f0;
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding-top: 25px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------
# NAVIGATION
# ------------------------------------------------

nav1, nav2 = st.columns([3, 2])

with nav1:
    st.markdown(
        '<div class="brand">AUTO<span>VALUE</span></div>',
        unsafe_allow_html=True
    )

with nav2:
    st.markdown(
        '<div style="text-align:right;padding-top:8px" class="nav-text">'
        'VEHICLE VALUATION &nbsp;&nbsp; ABOUT'
        '</div>',
        unsafe_allow_html=True
    )


# ------------------------------------------------
# HERO
# ------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">SMART VEHICLE VALUATION</div>
    <h1>Know what your vehicle is worth.</h1>
    <p>
        Get an estimated resale value using machine learning.
        Enter your vehicle information and receive a valuation
        based on its specifications and usage history.
    </p>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------
# MODEL INFORMATION
# ------------------------------------------------

st.markdown(
    '<div class="section-title">Our valuation model</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Transparency about the technology behind your estimate.'
    '</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">MODEL</div>
        <div class="metric-value" style="font-size:17px">
            {meta['model_name']}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">TEST R² SCORE</div>
        <div class="metric-value">
            {meta['test_metrics']['R2']:.2f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">TEST MAE</div>
        <div class="metric-value">
            ₹{meta['test_metrics']['MAE (lakhs)']:.2f} L
        </div>
    </div>
    """, unsafe_allow_html=True)


# ------------------------------------------------
# VEHICLE VALUATION FORM
# ------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="section-title">Vehicle information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Provide accurate information for a more meaningful estimate.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("valuation_form"):

    st.markdown("### 01 — Basic vehicle details")

    col1, col2 = st.columns(2)

    with col1:
        car_name = st.selectbox(
            "Vehicle model",
            meta["known_car_names"],
            index=(
                meta["known_car_names"].index("city")
                if "city" in meta["known_car_names"] else 0
            )
        )

        year_min, year_max = meta["year_range"]

        year = st.number_input(
            "Manufacturing year",
            min_value=int(year_min),
            max_value=CURRENT_YEAR,
            value=min(2016, CURRENT_YEAR, int(year_max)),
            step=1
        )

        present_price = st.number_input(
            "Reference new vehicle price (₹ Lakhs)",
            min_value=0.1,
            max_value=150.0,
            value=8.0,
            step=0.1,
            help=(
                "Use the reference price definition from your training "
                "dataset, not an assumed live showroom price."
            )
        )

    with col2:
        fuel = st.selectbox(
            "Fuel type",
            meta["fuel_types"],
            index=(
                meta["fuel_types"].index("Petrol")
                if "Petrol" in meta["fuel_types"] else 0
            )
        )

        transmission = st.selectbox(
            "Transmission",
            meta["transmissions"],
            index=(
                meta["transmissions"].index("Manual")
                if "Manual" in meta["transmissions"] else 0
            )
        )

    st.markdown("---")
    st.markdown("### 02 — Usage and ownership")

    col3, col4 = st.columns(2)

    with col3:
        driven_kms = st.number_input(
            "Total kilometres driven",
            min_value=0,
            max_value=600000,
            value=30000,
            step=1000
        )

        owner = st.selectbox(
            "Number of previous owners",
            [0, 1, 2, 3],
            help="0 means first owner."
        )

    with col4:
        seller = st.selectbox(
            "Seller category",
            meta["seller_types"]
        )

        st.markdown("""
        <div style="padding:12px;background:#f1f5f9;
                    border-radius:9px;margin-top:10px">
            <div style="font-size:12px;color:#64748b">
                VALUATION INFORMATION
            </div>
            <div style="font-size:13px;color:#334155;
                        margin-top:6px">
                The estimate uses the vehicle features supported
                by the trained machine learning model.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    submitted = st.form_submit_button(
        "Calculate estimated vehicle value →",
        use_container_width=True
    )


# ------------------------------------------------
# PREDICTION
# ------------------------------------------------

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

    try:
        price = float(pipeline.predict(row)[0])

        st.markdown("---")
        st.markdown(
            '<div class="section-title">Your valuation result</div>',
            unsafe_allow_html=True
        )

        if price < 0:
            st.error(
                "The model returned a negative price. "
                "This is not a valid valuation. "
                "Consider retraining or improving the model."
            )
        else:

            mae = float(meta["test_metrics"]["MAE (lakhs)"])

            lower = max(0, price - mae)
            upper = price + mae

            # Vehicle result
            left, right = st.columns([1.3, 1])

            with left:

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        ESTIMATED RESALE VALUE
                    </div>
                    <div class="result-price">
                        ₹ {price:.2f} Lakh
                    </div>
                    <div class="result-description">
                        Approximately ₹ {price * 100000:,.0f}
                    </div>
                    <hr style="border:0;border-top:1px solid #e2e8f0">
                    <div style="color:#64748b;font-size:12px">
                        Indicative MAE-based error band
                    </div>
                    <div style="font-size:21px;font-weight:700;
                                color:#172033;margin-top:8px">
                        ₹ {lower:.2f} – {upper:.2f} Lakh
                    </div>
                    <div class="result-description">
                        Prediction ± test-set MAE. This is not
                        a statistical confidence interval.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with right:

                st.markdown("#### Vehicle summary")

                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">MODEL</div>
                    <div style="font-weight:700">{car_name}</div>
                    <hr>
                    <div class="metric-label">MANUFACTURING YEAR</div>
                    <div style="font-weight:700">{int(year)}</div>
                    <hr>
                    <div class="metric-label">KILOMETRES DRIVEN</div>
                    <div style="font-weight:700">
                        {driven_kms:,} km
                    </div>
                    <hr>
                    <div class="metric-label">FUEL / TRANSMISSION</div>
                    <div style="font-weight:700">
                        {fuel} / {transmission}
                    </div>
                    <hr>
                    <div class="metric-label">PREVIOUS OWNERS</div>
                    <div style="font-weight:700">{owner}</div>
                </div>
                """, unsafe_allow_html=True)

            # Input and model warnings
            if year < year_min or year > year_max:
                st.warning(
                    f"This vehicle's manufacturing year is outside "
                    f"the training range ({year_min}–{year_max}). "
                    "The estimate may be less reliable."
                )

            if driven_kms > 250000:
                st.warning(
                    "The mileage is relatively high. "
                    "Check whether similar mileage values exist "
                    "in the training data."
                )

            if price > present_price:
                st.warning(
                    "The predicted resale value exceeds the reference "
                    "new price. Verify your inputs and treat this result "
                    "with caution."
                )

            st.info(
                "This is a machine-learning estimate, not a confirmed "
                "market quotation. Actual resale value depends on "
                "condition, location, service history, demand and other "
                "factors not included in this model."
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ------------------------------------------------
# ABOUT SECTION
# ------------------------------------------------

st.markdown("---")

with st.expander("About the valuation technology"):

    st.markdown("""
    ### How AutoValue works

    AutoValue uses a trained regression model to estimate
    used vehicle selling prices.

    **Model inputs**
    - Vehicle model
    - Manufacturing year
    - Reference new vehicle price
    - Kilometres driven
    - Fuel type
    - Seller category
    - Transmission
    - Previous owners

    **Dataset limitations**

    - Approximately 300 vehicle listings.
    - Training data represents the Indian market.
    - Vehicle condition is not included.
    - Accident and service history are not included.
    - Location and regional market demand are not included.
    - Horsepower and engine specifications are not included.

    **Understanding the metrics**

    - R² measures how much variation in test-set prices
      the model explains.
    - MAE measures the average absolute prediction error
      on the test set.
    - The displayed error band is a simple MAE-based
      reference, not a guaranteed range.

    AutoValue does not currently access live vehicle listings.
    """)


# ------------------------------------------------
# FOOTER
# ------------------------------------------------

st.markdown("""
<div class="footer">
    <div style="font-size:17px;font-weight:800;color:#334155">
        AUTO<span style="color:#2563eb">VALUE</span>
    </div>
    <br>
    Intelligent Vehicle Price Estimation
    <br><br>
    Built with Python · Pandas · Scikit-learn · Streamlit
    <br><br>
    © 2026 AutoValue. Estimates are for informational purposes only.
</div>
""", unsafe_allow_html=True)
