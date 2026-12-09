
"""
AUTOVALUE - Premium Vehicle Price Predictor
Dark Automotive Web Application

Run:
    streamlit run app.py
"""

import datetime
import html

import joblib
import pandas as pd
import streamlit as st

import car_features as cf  # Required for loading the trained pipeline


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoValue | Vehicle Valuation",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CURRENT_YEAR = datetime.date.today().year


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("car_price_model.joblib")


try:
    bundle = load_model()
    pipeline = bundle["pipeline"]
    meta = bundle["metadata"]

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()



# ============================================================
# CUSTOM CSS - AUTOVALUE
# ============================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080e1b;
    --panel: #111d30;
    --blue: #3985ff;
    --cyan: #36c5e8;
    --text: #f4f7fc;
    --muted: #91a4bd;
}

/* GLOBAL BACKGROUND */

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1350px !important;
    padding: 1.5rem 2rem 3rem !important;
}

#MainMenu, footer {
    visibility: hidden;
}

/* BRAND */

.brand {
    font-size: 28px;
    font-weight: 800;
    color: white;
}

.brand span {
    color: var(--blue);
}

.nav-text {
    text-align: right;
    color: var(--muted);
    font-size: 12px;
    padding-top: 10px;
}

/* HERO - PHOTOGRAPHIC BACKGROUND */

.hero {
    min-height: 350px;
    padding: 45px;
    margin: 25px 0 45px;
    border-radius: 20px;
    border: 1px solid #263f65;

    display: flex;
    flex-direction: column;
    justify-content: center;

    background:
        linear-gradient(
            90deg,
            rgba(5,12,25,.96),
            rgba(5,12,25,.72),
            rgba(5,12,25,.15)
        ),
        url("https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center;
}

.hero-tag {
    color: #66aaff;
    font-weight: 800;
    letter-spacing: 2px;
    font-size: 12px;
}

.hero h1 {
    color: white !important;
    font-size: clamp(32px, 4vw, 50px);
    font-weight: 800;
    max-width: 650px;
    line-height: 1.2;
}

.hero p {
    color: #d0dced !important;
    max-width: 550px;
    line-height: 1.8;
}

.hero-line {
    width: 65px;
    height: 5px;
    background: linear-gradient(90deg, #3985ff, #36c5e8);
    border-radius: 10px;
}

/* HEADINGS */

.section-heading {
    color: white;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 22px;
}

/* PERFORMANCE CARDS */

.performance-card {
    background: linear-gradient(145deg, #192b45, #101a2c);
    border: 1px solid #304968;
    border-radius: 14px;
    padding: 22px;
    min-height: 110px;
}

.performance-label {
    color: #91a4bd;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.performance-value {
    color: #65a5ff;
    font-size: 26px;
    font-weight: 800;
    margin-top: 12px;
}

.performance-note {
    color: #91a4bd;
    font-size: 11px;
}

/* FORM */

[data-testid="stForm"] {
    background: #111f34 !important;
    border: 1px solid #304563 !important;
    border-radius: 18px !important;
    padding: 25px !important;
}

/* FORM HEADINGS */

.form-step {
    color: white;
    font-size: 17px;
    font-weight: 800;
    margin: 15px 0 20px;
}

/* INPUTS */

label,
[data-testid="stWidgetLabel"] p {
    color: #d5e1f1 !important;
}

.stSelectbox [data-baseweb="select"] > div {
    background: #1a2940 !important;
    border: 1px solid #344965 !important;
    color: white !important;
}

.stNumberInput input {
    background: #1a2940 !important;
    border: 1px solid #344965 !important;
    color: white !important;
}

/* BUTTON */

.stFormSubmitButton button {
    background: linear-gradient(100deg, #2563eb, #3985ff) !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
    height: 52px;
    font-weight: 800 !important;
}

/* PREDICTION RESULT */

.result-section {
    background:
        radial-gradient(circle at top right, rgba(20,184,166,.2), transparent 50%),
        linear-gradient(135deg, #102d38, #102033);

    border: 1px solid #187b7c;
    border-radius: 18px;
    padding: 30px;
    min-height: 280px;
}

.result-badge {
    color: #5eead4;
    font-weight: 800;
    font-size: 12px;
}

.result-label {
    color: #91b5c2;
    font-size: 12px;
    margin-top: 25px;
}

.result-price {
    color: white;
    font-size: 42px;
    font-weight: 800;
}

.result-rupees {
    color: #a5c4ce;
}

.range-panel {
    background: rgba(5,15,27,.5);
    border: 1px solid #28627b;
    border-radius: 12px;
    padding: 18px;
    margin-top: 25px;
}

.range-title {
    color: #91b5c2;
    font-size: 11px;
}

.range-value {
    color: white;
    font-size: 22px;
    font-weight: 800;
}

/* VEHICLE SUMMARY */

.vehicle-summary {
    background: #172941;
    border: 1px solid #304968;
    border-radius: 18px;
    padding: 25px;
    min-height: 280px;
}

.summary-title {
    color: white;
    font-size: 18px;
    font-weight: 800;
    margin-bottom: 20px;
}

.summary-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 0;
    border-bottom: 1px solid #30415b;
    font-size: 12px;
}

.summary-label {
    color: #91a4bd;
}

.summary-value {
    color: white;
    font-weight: 700;
    text-align: right;
}

/* INSIGHTS */

.insight-panel {
    background: linear-gradient(100deg, #102a47, #12344e);
    border: 1px solid #275c84;
    border-radius: 14px;
    padding: 22px;
    margin-top: 22px;
}

.insight-title {
    color: #65b7ff;
    font-weight: 800;
}

.insight-description {
    color: #c1d5eb;
    font-size: 13px;
    line-height: 1.8;
}

/* ABOUT */

[data-testid="stExpander"] {
    background: #111d30 !important;
    border: 1px solid #304563 !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary {
    color: white !important;
}

/* FOOTER */

.footer {
    background: #0d1727;
    border-top: 1px solid #253751;
    margin-top: 45px;
    padding: 30px;
    text-align: center;
    color: #91a4bd;
    font-size: 12px;
}

.footer-brand {
    color: white;
    font-size: 24px;
    font-weight: 800;
}

.footer-brand span {
    color: #3985ff;
}

hr {
    border-color: #293d58 !important;
}

/* MOBILE */

@media(max-width: 768px) {
    .block-container {
        padding: 1rem !important;
    }

    .hero {
        padding: 25px;
        min-height: 300px;
    }

    .hero h1 {
        font-size: 32px;
    }

    .result-price {
        font-size: 32px;
    }
}

</style>
""")



# ============================================================
# 4. NAVIGATION
# ============================================================

nav_left, nav_right = st.columns([3, 2])

with nav_left:
    st.markdown("""
    <div class="brand">
        🚘 AUTO<span>VALUE</span>
    </div>
    """, unsafe_allow_html=True)

with nav_right:
    st.markdown("""
    <div class="nav-text">
        HOME &nbsp;&nbsp; • &nbsp;&nbsp;
        VALUATION &nbsp;&nbsp; • &nbsp;&nbsp;
        ABOUT
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 5. HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">

    <div class="hero-tag">
        ✦ &nbsp; SMART VEHICLE VALUATION
    </div>

    <h1>
        Know what your vehicle is
        <span style="color:#3985ff">worth.</span>
    </h1>

    <p>
        Discover your vehicle's estimated resale value through
        intelligent machine learning. Enter your vehicle details
        and receive an instant data-driven estimate.
    </p>

    <div class="hero-line"></div>

</div>
""", unsafe_allow_html=True)


# ============================================================
# 6. MODEL PERFORMANCE
# ============================================================

st.markdown("""
<div class="section-heading">
    Model Performance
</div>

<div class="section-description">
    Transparent information about the trained prediction model.
</div>
""", unsafe_allow_html=True)

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.markdown(f"""
    <div class="performance-card">

        <div class="performance-label">
            MACHINE LEARNING MODEL
        </div>

        <div class="performance-value" style="font-size:18px">
            {html.escape(str(meta['model_name']))}
        </div>

        <div class="performance-note">
            Trained regression pipeline
        </div>

    </div>
    """, unsafe_allow_html=True)

with metric2:

    st.markdown(f"""
    <div class="performance-card">

        <div class="performance-label">
            TEST R² SCORE
        </div>

        <div class="performance-value">
            {meta['test_metrics']['R2']:.2f}
        </div>

        <div class="performance-note">
            Test-set model performance
        </div>

    </div>
    """, unsafe_allow_html=True)

with metric3:

    st.markdown(f"""
    <div class="performance-card">

        <div class="performance-label">
            MEAN ABSOLUTE ERROR
        </div>

        <div class="performance-value">
            ₹{meta['test_metrics']['MAE (lakhs)']:.2f} L
        </div>

        <div class="performance-note">
            Average test-set prediction error
        </div>

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 7. VEHICLE VALUATION FORM
# ============================================================

st.markdown("---")

st.markdown("""
<div class="section-heading">
    Calculate Your Vehicle Value
</div>

<div class="section-description">
    Complete the vehicle information to receive your estimated
    resale valuation.
</div>
""", unsafe_allow_html=True)


year_min, year_max = meta["year_range"]

default_year = min(2016, CURRENT_YEAR, int(year_max))
default_year = max(int(year_min), default_year)

default_car = (
    meta["known_car_names"].index("city")
    if "city" in meta["known_car_names"] else 0
)

default_fuel = (
    meta["fuel_types"].index("Petrol")
    if "Petrol" in meta["fuel_types"] else 0
)

default_transmission = (
    meta["transmissions"].index("Manual")
    if "Manual" in meta["transmissions"] else 0
)


with st.form("vehicle_form"):

    # ------------------------------------------
    # STEP 01
    # ------------------------------------------

    st.markdown("""
    <div class="form-step">
        <span class="step-number">01</span>
        Basic Vehicle Information
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:

        car_name = st.selectbox(
            "Vehicle Model",
            meta["known_car_names"],
            index=default_car
        )

    with c2:

        year = st.number_input(
            "Manufacturing Year",
            min_value=int(year_min),
            max_value=CURRENT_YEAR,
            value=int(default_year),
            step=1
        )

    with c3:

        present_price = st.number_input(
            "Reference New Price (₹ Lakhs)",
            min_value=0.1,
            max_value=150.0,
            value=8.0,
            step=0.1,
            help="Use the same price definition used in your training dataset."
        )

    st.markdown("---")

    # ------------------------------------------
    # STEP 02
    # ------------------------------------------

    st.markdown("""
    <div class="form-step">
        <span class="step-number">02</span>
        Technical Specifications
    </div>
    """, unsafe_allow_html=True)

    c4, c5 = st.columns(2)

    with c4:

        fuel = st.selectbox(
            "Fuel Type",
            meta["fuel_types"],
            index=default_fuel
        )

    with c5:

        transmission = st.selectbox(
            "Transmission",
            meta["transmissions"],
            index=default_transmission
        )

    st.markdown("---")

    # ------------------------------------------
    # STEP 03
    # ------------------------------------------

    st.markdown("""
    <div class="form-step">
        <span class="step-number">03</span>
        Usage and Ownership
    </div>
    """, unsafe_allow_html=True)

    c6, c7, c8 = st.columns(3)

    with c6:

        driven_kms = st.number_input(
            "Total Kilometres Driven",
            min_value=0,
            max_value=600000,
            value=30000,
            step=1000
        )

    with c7:

        owner = st.selectbox(
            "Previous Owners",
            [0, 1, 2, 3],
            help="0 means first owner."
        )

    with c8:

        seller = st.selectbox(
            "Seller Type",
            meta["seller_types"]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "⚡  CALCULATE VEHICLE PRICE",
        use_container_width=True
    )


# ============================================================
# 8. PREDICTION
# ============================================================

if submitted:

    input_data = pd.DataFrame([{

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

        price = float(pipeline.predict(input_data)[0])

        st.markdown("---")

        if price < 0:

            st.error(
                "The model returned a negative prediction. "
                "Please review the model and training data."
            )

        else:

            mae = float(
                meta["test_metrics"]["MAE (lakhs)"]
            )

            lower = max(0, price - mae)
            upper = price + mae

            # ----------------------------------
            # RESULT HEADING
            # ----------------------------------

            st.markdown("""
            <div class="section-heading">
                Your Valuation Report
            </div>

            <div class="section-description">
                Your vehicle's estimated resale price and
                submitted vehicle details.
            </div>
            """, unsafe_allow_html=True)

            result_col, summary_col = st.columns([1.15, 1])

            # ----------------------------------
            # PRICE RESULT
            # ----------------------------------

            with result_col:

                st.markdown(f"""

                <div class="result-section">

                    <div class="result-badge">
                        ✓ &nbsp; VALUATION COMPLETED
                    </div>

                    <div class="result-label">
                        ESTIMATED RESALE VALUE
                    </div>

                    <div class="result-price">
                        ₹ {price:.2f} Lakh
                    </div>

                    <div class="result-rupees">
                        Approximately ₹ {price * 100000:,.0f}
                    </div>

                    <div class="range-panel">

                        <div class="range-title">
                            INDICATIVE MAE-BASED ERROR BAND
                        </div>

                        <div class="range-value">
                            ₹ {lower:.2f} – {upper:.2f} Lakh
                        </div>

                        <div class="range-note">
                            Prediction ± test-set MAE.
                            This is not a statistical confidence interval.
                        </div>

                    </div>

                </div>

                """, unsafe_allow_html=True)

            # ----------------------------------
            # VEHICLE SUMMARY
            # ----------------------------------

            with summary_col:

                safe_car = html.escape(str(car_name))
                safe_fuel = html.escape(str(fuel))
                safe_transmission = html.escape(str(transmission))
                safe_seller = html.escape(str(seller))

                st.markdown(f"""

                <div class="vehicle-summary">

                    <div class="summary-title">
                        🚘 &nbsp; Vehicle Details
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Vehicle</span>
                        <span class="summary-value">{safe_car}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Year</span>
                        <span class="summary-value">{int(year)}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Reference Price</span>
                        <span class="summary-value">₹{present_price:.2f} L</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Fuel</span>
                        <span class="summary-value">{safe_fuel}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Transmission</span>
                        <span class="summary-value">{safe_transmission}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Mileage</span>
                        <span class="summary-value">{driven_kms:,} km</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Previous Owners</span>
                        <span class="summary-value">{owner}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Seller Type</span>
                        <span class="summary-value">{safe_seller}</span>
                    </div>

                </div>

                """, unsafe_allow_html=True)

            # ----------------------------------
            # VALIDATION WARNINGS
            # ----------------------------------

            if year < year_min or year > year_max:

                st.warning(
                    f"Your vehicle year is outside the model's "
                    f"training range ({year_min}–{year_max}). "
                    "This estimate may be less reliable."
                )

            if price > present_price:

                st.warning(
                    "The predicted resale price exceeds the reference "
                    "new price. Please verify your inputs."
                )

            # ----------------------------------
            # MARKET LIMITATIONS
            # ----------------------------------

            st.markdown("""

            <div class="insight-panel">

                <div class="insight-title">
                    💡 &nbsp; Understanding Your Valuation
                </div>

                <div class="insight-description">

                    Your estimated price is calculated using the
                    vehicle features supported by the trained
                    machine learning model.

                    <br><br>

                    Actual resale values can vary depending on
                    vehicle condition, accident history, service
                    records, location and current market demand.

                    AutoValue does not currently retrieve live
                    vehicle listings.

                </div>

            </div>

            """, unsafe_allow_html=True)

            st.info(
                "This is an indicative machine learning estimate, "
                "not a guaranteed selling price or professional appraisal."
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# ============================================================
# 9. ABOUT AUTO VALUE
# ============================================================

st.markdown("---")

st.markdown("""
<div class="section-heading">
    About AutoValue
</div>

<div class="section-description">
    Learn about the technology and data behind your valuation.
</div>
""", unsafe_allow_html=True)


with st.expander("Explore the machine learning model"):

    st.markdown("""
    ### How it works

    AutoValue uses a trained regression pipeline to estimate
    used vehicle selling prices.

    ### Model features

    - Vehicle model
    - Manufacturing year
    - Reference new vehicle price
    - Kilometres driven
    - Fuel type
    - Seller category
    - Transmission
    - Previous owners

    ### Evaluation metrics

    **R² Score:** Measures how much variation in test-set prices
    is explained by the model.

    **MAE:** Measures the average absolute prediction error
    on the test set.

    ### Dataset limitations

    - Approximately 300 vehicle listings.
    - Training data represents the Indian vehicle market.
    - Vehicle condition is not included.
    - Accident and service history are not included.
    - Location and regional market demand are not included.
    - Horsepower and engine specifications are not included.

    ### Important information

    AutoValue is an educational machine learning application
    providing indicative price estimates. It does not currently
    provide live market valuations.
    """)


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown("""
<div class="footer">

    <div class="footer-brand">
        AUTO<span>VALUE</span>
    </div>

    Intelligent Vehicle Price Estimation

    <br>

    Built with Python · Pandas · Scikit-learn · Streamlit

    <br><br>

    © 2026 AutoValue. All rights reserved.

    <br>

    Estimates are for informational purposes only.

</div>
""", unsafe_allow_html=True)
