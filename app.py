

"""
AutoValue - Used Vehicle Price Predictor
Premium Dark Automotive Interface

Run:
    streamlit run app.py
"""

import datetime
import html

import joblib
import pandas as pd
import streamlit as st

import car_features as cf  # Required for joblib pipeline loading


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoValue | Vehicle Valuation",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CURRENT_YEAR = datetime.date.today().year


# ============================================================
# 2. LOAD MACHINE LEARNING MODEL
# ============================================================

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


# ============================================================
# 3. CUSTOM CSS - PREMIUM DARK THEME
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');


/* =====================================
   GLOBAL THEME
===================================== */

:root {
    --bg: #070d19;
    --panel: #101b2e;
    --panel2: #15243a;
    --border: #263b59;
    --blue: #3985ff;
    --cyan: #39c6e8;
    --green: #34d399;
    --text: #f1f5fb;
    --muted: #91a4bd;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu,
footer {
    visibility: hidden;
}

.block-container {
    max-width: 1400px;
    padding: 1.5rem 2rem 3rem;
}


/* =====================================
   BRAND / NAVIGATION
===================================== */

.brand {
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: white;
}

.brand span {
    color: var(--blue);
}

.nav-label {
    text-align: right;
    color: #91a4bd;
    font-size: 12px;
    font-weight: 600;
    padding-top: 10px;
    letter-spacing: 1px;
}


/* =====================================
   HERO SECTION
===================================== */

.hero {
    position: relative;
    overflow: hidden;

    background:
        radial-gradient(
            ellipse at 85% 15%,
            rgba(37,99,235,0.32),
            transparent 42%
        ),
        radial-gradient(
            ellipse at 10% 100%,
            rgba(14,165,233,0.12),
            transparent 40%
        ),
        linear-gradient(
            120deg,
            #14243e,
            #0d1729 75%
        );

    border: 1px solid #263f65;
    border-radius: 22px;

    padding: 48px 42px;
    margin: 25px 0 35px;

    box-shadow: 0 15px 50px rgba(0,0,0,0.25);
}

.hero-tag {
    display: inline-block;
    color: #63a7ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
}

.hero h1 {
    color: white !important;
    font-size: clamp(32px, 4vw, 48px);
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1.15;
    max-width: 700px;
    margin: 18px 0;
}

.hero p {
    color: #b4c4da !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 580px;
}

.hero-line {
    height: 5px;
    width: 65px;
    background: linear-gradient(90deg, #3985ff, #39c6e8);
    border-radius: 10px;
    margin-top: 22px;
}


/* =====================================
   SECTION HEADINGS
===================================== */

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #f1f5fb;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #91a4bd !important;
    font-size: 13px;
    margin-bottom: 22px;
}


/* =====================================
   METRIC CARDS
===================================== */

.metric-box {
    background: linear-gradient(
        140deg,
        #15243b,
        #101b2e
    );

    border: 1px solid #2b4262;
    padding: 20px;
    border-radius: 14px;
    min-height: 95px;
}

.metric-label {
    font-size: 11px;
    font-weight: 700;
    color: #8fa6c4 !important;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 24px;
    font-weight: 800;
    color: #60a5fa !important;
    margin-top: 10px;
}


/* =====================================
   INPUT FORM
===================================== */

[data-testid="stForm"] {
    background: linear-gradient(
        145deg,
        #101d32,
        #0d1829
    ) !important;

    border: 1px solid #2b4262 !important;
    border-radius: 17px !important;
    padding: 25px !important;
}

h3 {
    color: #e7efff !important;
    font-size: 17px !important;
    font-weight: 700 !important;
}

label,
[data-testid="stWidgetLabel"] p {
    color: #d5e1f1 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}


/* =====================================
   SELECT BOXES
===================================== */

.stSelectbox [data-baseweb="select"] > div {
    background: #1a2940 !important;
    border: 1px solid #344965 !important;
    border-radius: 9px !important;
    color: white !important;
}

.stSelectbox [data-baseweb="select"] * {
    color: white !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="list"] {
    background: #17263d !important;
}

[data-baseweb="menu"] * {
    color: white !important;
}


/* =====================================
   NUMBER INPUTS
===================================== */

.stNumberInput input {
    background: #1a2940 !important;
    border: 1px solid #344965 !important;
    color: white !important;
    border-radius: 9px !important;
}

.stNumberInput button {
    background: #243752 !important;
    color: white !important;
    border-color: #344965 !important;
}


/* =====================================
   BUTTONS
===================================== */

.stButton button,
.stFormSubmitButton button {

    background: linear-gradient(
        100deg,
        #2563eb,
        #3985ff
    ) !important;

    border: 1px solid #5796ff !important;
    border-radius: 10px !important;

    height: 52px;

    color: white !important;
    font-weight: 700 !important;

    transition: all 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {

    background: linear-gradient(
        100deg,
        #1d4ed8,
        #2563eb
    ) !important;

    box-shadow: 0 5px 25px rgba(37,99,235,0.3);

    transform: translateY(-2px);
}


/* =====================================
   PREDICTION RESULT
===================================== */

.result-card {

    background:
        radial-gradient(
            circle at 100% 0%,
            rgba(20,184,166,0.17),
            transparent 45%
        ),
        linear-gradient(
            140deg,
            #102a36,
            #102033
        );

    border: 1px solid #167d80;
    border-radius: 18px;

    padding: 30px;
    margin-top: 15px;

    box-shadow: 0 12px 35px rgba(0,0,0,0.2);
}

.result-label {
    color: #55d6c2 !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.result-price {
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    color: white !important;
    margin: 12px 0;
}

.result-description {
    color: #9db4c9 !important;
    font-size: 13px;
}

.result-range {
    background: rgba(4,15,29,0.45);
    border: 1px solid #28627b;
    border-radius: 12px;
    padding: 16px;
    margin-top: 20px;
}

.result-range-label {
    color: #91a4bd;
    font-size: 12px;
}

.result-range-value {
    color: white;
    font-size: 22px;
    font-weight: 800;
    margin-top: 8px;
}


/* =====================================
   VEHICLE SUMMARY
===================================== */

.summary-card {
    background: linear-gradient(
        140deg,
        #15243b,
        #101b2e
    );

    border: 1px solid #2b4262;
    border-radius: 15px;

    padding: 22px;
    margin-top: 15px;
}

.summary-heading {
    color: white;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 20px;
}

.summary-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 0;
    border-bottom: 1px solid #263b59;
    font-size: 13px;
}

.summary-row:last-child {
    border-bottom: none;
}

.summary-label {
    color: #91a4bd;
}

.summary-value {
    color: #f1f5fb;
    font-weight: 600;
    text-align: right;
}


/* =====================================
   INSIGHTS
===================================== */

.insight-card {
    background: linear-gradient(
        100deg,
        #102b46,
        #10314a
    );

    border: 1px solid #24618a;
    border-radius: 12px;

    padding: 18px;
    margin-top: 18px;
}

.insight-heading {
    color: #60baff;
    font-size: 14px;
    font-weight: 800;
}

.insight-text {
    color: #c1d5eb;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 7px;
}


/* =====================================
   ALERTS
===================================== */

[data-testid="stAlert"] {
    background: #14243a !important;
    border: 1px solid #344d6e !important;
    border-radius: 10px !important;
}


/* =====================================
   EXPANDER
===================================== */

[data-testid="stExpander"] {
    background: #101b2e !important;
    border: 1px solid #263b59 !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary {
    color: white !important;
}


/* =====================================
   DIVIDERS
===================================== */

hr {
    border-color: #293d58 !important;
}


/* =====================================
   FOOTER
===================================== */

.footer {
    border-top: 1px solid #263b59;
    text-align: center;
    color: #7186a2;
    font-size: 12px;
    padding-top: 25px;
    margin-top: 45px;
}

.footer-brand {
    font-size: 21px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.footer-brand span {
    color: #3985ff;
}


/* =====================================
   RESPONSIVE DESIGN
===================================== */

@media(max-width: 768px) {

    .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 32px;
    }

    .result-price {
        font-size: 32px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. NAVIGATION / BRAND
# ============================================================

nav1, nav2 = st.columns([3, 2])

with nav1:

    st.markdown("""
    <div class="brand">
        🚘 AUTO<span>VALUE</span>
    </div>
    """, unsafe_allow_html=True)

with nav2:

    st.markdown("""
    <div class="nav-label">
        VEHICLE VALUATION &nbsp;&nbsp; • &nbsp;&nbsp; SMART INSIGHTS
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
<div class="section-title">
    Model Performance
</div>

<div class="section-subtitle">
    Performance information from the trained machine learning model.
</div>
""", unsafe_allow_html=True)


m1, m2, m3 = st.columns(3)

with m1:

    st.markdown(f"""
    <div class="metric-box">

        <div class="metric-label">
            REGRESSION MODEL
        </div>

        <div class="metric-value" style="font-size:18px">
            {html.escape(str(meta['model_name']))}
        </div>

    </div>
    """, unsafe_allow_html=True)


with m2:

    st.markdown(f"""
    <div class="metric-box">

        <div class="metric-label">
            TEST R² SCORE
        </div>

        <div class="metric-value">
            {meta['test_metrics']['R2']:.2f}
        </div>

    </div>
    """, unsafe_allow_html=True)


with m3:

    st.markdown(f"""
    <div class="metric-box">

        <div class="metric-label">
            TEST MAE
        </div>

        <div class="metric-value">
            ₹{meta['test_metrics']['MAE (lakhs)']:.2f} L
        </div>

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 7. VEHICLE INPUT FORM
# ============================================================

st.markdown("---")

st.markdown("""
<div class="section-title">
    Vehicle Valuation
</div>

<div class="section-subtitle">
    Enter the information below to calculate an estimated resale value.
</div>
""", unsafe_allow_html=True)


year_min, year_max = meta["year_range"]

# Prevent invalid default values if training year range changes.
default_year = min(2016, CURRENT_YEAR, int(year_max))
default_year = max(int(year_min), default_year)

default_fuel = (
    meta["fuel_types"].index("Petrol")
    if "Petrol" in meta["fuel_types"] else 0
)

default_transmission = (
    meta["transmissions"].index("Manual")
    if "Manual" in meta["transmissions"] else 0
)

default_car = (
    meta["known_car_names"].index("city")
    if "city" in meta["known_car_names"] else 0
)


with st.form("vehicle_valuation_form"):

    # ----------------------------------------------
    # BASIC DETAILS
    # ----------------------------------------------

    st.markdown("### 🚘 01 — Basic Vehicle Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        car_name = st.selectbox(
            "Vehicle Model",
            meta["known_car_names"],
            index=default_car
        )

    with col2:

        year = st.number_input(
            "Manufacturing Year",
            min_value=int(year_min),
            max_value=CURRENT_YEAR,
            value=int(default_year),
            step=1
        )

    with col3:

        present_price = st.number_input(
            "Reference New Price (₹ Lakhs)",
            min_value=0.1,
            max_value=150.0,
            value=8.0,
            step=0.1,
            help="Use the same price definition used in the training dataset."
        )


    # ----------------------------------------------
    # TECHNICAL DETAILS
    # ----------------------------------------------

    st.markdown("---")

    st.markdown("### ⚙️ 02 — Technical Specifications")

    col4, col5 = st.columns(2)

    with col4:

        fuel = st.selectbox(
            "Fuel Type",
            meta["fuel_types"],
            index=default_fuel
        )

    with col5:

        transmission = st.selectbox(
            "Transmission",
            meta["transmissions"],
            index=default_transmission
        )


    # ----------------------------------------------
    # USAGE DETAILS
    # ----------------------------------------------

    st.markdown("---")

    st.markdown("### 📊 03 — Usage & Ownership")

    col6, col7, col8 = st.columns(3)

    with col6:

        driven_kms = st.number_input(
            "Kilometres Driven",
            min_value=0,
            max_value=600000,
            value=30000,
            step=1000
        )

    with col7:

        owner = st.selectbox(
            "Previous Owners",
            [0, 1, 2, 3],
            help="0 = First owner"
        )

    with col8:

        seller = st.selectbox(
            "Seller Type",
            meta["seller_types"]
        )


    st.markdown("---")

    submitted = st.form_submit_button(
        "⚡  PREDICT VEHICLE PRICE",
        use_container_width=True
    )


# ============================================================
# 8. PREDICTION ENGINE
# ============================================================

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

        st.markdown("""
        <div class="section-title">
            Your Valuation Result
        </div>

        <div class="section-subtitle">
            Your vehicle's estimated resale value based on the trained model.
        </div>
        """, unsafe_allow_html=True)


        # ------------------------------------------
        # NEGATIVE PREDICTION CHECK
        # ------------------------------------------

        if price < 0:

            st.error(
                "The model returned a negative price. "
                "This is not a valid vehicle valuation. "
                "Consider reviewing the model and training data."
            )

        else:

            mae = float(
                meta["test_metrics"]["MAE (lakhs)"]
            )

            lower = max(0, price - mae)
            upper = price + mae


            # --------------------------------------
            # RESULT LAYOUT
            # --------------------------------------

            left, right = st.columns([1.25, 1])


            # --------------------------------------
            # PRICE RESULT
            # --------------------------------------

            with left:

                st.markdown(f"""

                <div class="result-card">

                    <div class="result-label">
                        ✓ &nbsp; ESTIMATED RESALE VALUE
                    </div>

                    <div class="result-price">
                        ₹ {price:.2f} Lakh
                    </div>

                    <div class="result-description">
                        Approximately ₹ {price * 100000:,.0f}
                    </div>

                    <div class="result-range">

                        <div class="result-range-label">
                            INDICATIVE MAE-BASED ERROR BAND
                        </div>

                        <div class="result-range-value">
                            ₹ {lower:.2f} – {upper:.2f} Lakh
                        </div>

                        <div class="result-description">
                            Prediction ± test-set MAE.
                            Not a guaranteed price range.
                        </div>

                    </div>

                </div>

                """, unsafe_allow_html=True)


            # --------------------------------------
            # VEHICLE SUMMARY
            # --------------------------------------

            with right:

                safe_car = html.escape(str(car_name))
                safe_fuel = html.escape(str(fuel))
                safe_transmission = html.escape(str(transmission))
                safe_seller = html.escape(str(seller))

                st.markdown(f"""

                <div class="summary-card">

                    <div class="summary-heading">
                        🚘 &nbsp; Vehicle Summary
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Model</span>
                        <span class="summary-value">{safe_car}</span>
                    </div>

                    <div class="summary-row">
                        <span class="summary-label">Year</span>
                        <span class="summary-value">{int(year)}</span>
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
                        <span class="summary-label">Seller</span>
                        <span class="summary-value">{safe_seller}</span>
                    </div>

                </div>

                """, unsafe_allow_html=True)


            # --------------------------------------
            # MODEL WARNINGS
            # --------------------------------------

            if year < year_min or year > year_max:

                st.warning(
                    f"The manufacturing year is outside the "
                    f"training range ({year_min}–{year_max}). "
                    "The estimate may be less reliable."
                )


            if price > present_price:

                st.warning(
                    "The estimated resale value exceeds the reference "
                    "new price. Please verify the inputs and interpret "
                    "the result cautiously."
                )


            # --------------------------------------
            # INSIGHTS
            # --------------------------------------

            st.markdown(f"""

            <div class="insight-card">

                <div class="insight-heading">
                    💡 &nbsp; Understanding Your Valuation
                </div>

                <div class="insight-text">
                    Your estimated price is generated using the
                    vehicle's model, age, reference price, mileage,
                    fuel type, transmission, seller category and
                    ownership information.

                    Actual resale value may differ depending on
                    vehicle condition, location, service history,
                    accident history and market demand.
                </div>

            </div>

            """, unsafe_allow_html=True)


            st.info(
                "AutoValue currently uses a trained dataset-based "
                "model. It does not retrieve live vehicle listings "
                "or guarantee an actual selling price."
            )


    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ============================================================
# 9. ABOUT THE MODEL
# ============================================================

st.markdown("---")

with st.expander("ℹ️ About AutoValue and its technology"):

    st.markdown("""
    ### How AutoValue works

    AutoValue uses a trained machine learning regression pipeline
    to estimate the selling price of used vehicles.

    ### Features used

    - Vehicle model
    - Manufacturing year
    - Reference new vehicle price
    - Kilometres driven
    - Fuel type
    - Seller category
    - Transmission
    - Previous owners

    ### Model evaluation

    **R² Score:** Measures how much variation in test-set prices
    is explained by the model.

    **Mean Absolute Error (MAE):** Measures the average absolute
    difference between predicted and actual prices on the test set.

    ### Dataset limitations

    - Approximately 300 vehicle listings.
    - Dataset represents the Indian vehicle market.
    - Vehicle condition is not included.
    - Accident and service history are not included.
    - Location and regional market demand are not included.
    - Horsepower and engine specifications are not included.

    ### Important

    AutoValue provides an indicative machine learning estimate.
    It is not a professional vehicle inspection or live market
    valuation service.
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

    <br><br>

    Powered by Python · Pandas · Scikit-learn · Streamlit

    <br><br>

    © 2026 AutoValue. All rights reserved.

    <br><br>

    <span style="color:#526984">
        Estimates are for informational purposes only.
    </span>

</div>

""", unsafe_allow_html=True)
