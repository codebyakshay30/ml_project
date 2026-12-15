import os
import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Page setup and visual styling
# ------------------------------------------------------------
st.set_page_config(
    page_title="Motor Claim Predictor | Case Study 31",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #071426;
        --panel: #0d2038;
        --panel2: #102944;
        --blue: #2f8cff;
        --cyan: #39d5e8;
        --text: #edf5ff;
        --muted: #9db1c9;
    }
    .stApp {
        background: radial-gradient(circle at 12% 0%, #153b65 0, #0a1b30 34%, #061222 75%);
        color: var(--text);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(4, 15, 29, 0.75); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--text) !important; }
    p, label, span, div { font-family: 'DM Sans', sans-serif; }
    [data-testid="stMarkdownContainer"] p { color: #c5d5e8; }
    .hero {
        padding: 30px 34px;
        border: 1px solid rgba(102, 169, 255, .28);
        border-radius: 24px;
        background: linear-gradient(115deg, rgba(18, 53, 91, .96), rgba(9, 27, 49, .96) 62%, rgba(11, 52, 76, .92));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .24);
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: ' '; position: absolute; width: 230px; height: 230px; right: -65px; top: -105px;
        border-radius: 50%; border: 1px solid rgba(57,213,232,.25);
        box-shadow: 0 0 0 28px rgba(57,213,232,.035), 0 0 0 58px rgba(57,213,232,.025);
    }
    .eyebrow { color: #6fe2f1; font-size: .76rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
    .hero-title { color: #fff; font-family: 'Manrope', sans-serif; font-size: clamp(2rem, 4vw, 3rem); font-weight: 800; line-height: 1.12; margin: 10px 0 9px; }
    .hero-sub { color: #c0d4eb; font-size: 1rem; max-width: 720px; line-height: 1.6; }
    .hero-chip { display: inline-block; margin-top: 18px; padding: 7px 12px; border-radius: 99px; color: #bcefff; background: rgba(47,140,255,.15); border: 1px solid rgba(91,178,255,.35); font-size: .78rem; font-weight: 700; }
    .section-heading { color: #f2f7ff; font-family: 'Manrope', sans-serif; font-size: 1.12rem; font-weight: 800; margin: 8px 0 3px; }
    .section-note { color: #8fa9c5; font-size: .83rem; margin-bottom: 13px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(15, 37, 63, .94), rgba(9, 26, 46, .94));
        border: 1px solid rgba(119, 169, 220, .18) !important;
        border-radius: 18px !important;
    }
    [data-testid="stNumberInput"] label, [data-testid="stSelectbox"] label { color: #c7d9ed !important; font-weight: 600 !important; font-size: .88rem !important; }
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #091a2e !important; color: #f4f8ff !important; border-color: #294663 !important; border-radius: 10px !important;
    }
    [data-testid="stNumberInput"] button { color: #b9d5f3 !important; }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #2479ee, #21b7d4) !important;
        color: white !important; border: 0 !important; border-radius: 12px !important;
        padding: .72rem 1.2rem !important; font-weight: 800 !important;
        box-shadow: 0 8px 24px rgba(32, 137, 232, .25);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(32,137,232,.34); }
    .result-card {
        background: linear-gradient(120deg, rgba(18, 55, 91, .98), rgba(10, 34, 57, .98));
        border: 1px solid rgba(69, 176, 235, .4); border-radius: 20px; padding: 24px 26px;
        box-shadow: 0 14px 40px rgba(0,0,0,.2); margin: 18px 0;
    }
    .result-label { color: #9fc4e8; font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; font-weight: 800; }
    .result-number { color: #fff; font-family: 'Manrope', sans-serif; font-size: 2.65rem; font-weight: 800; margin: 5px 0; }
    .result-caption { color: #bad0e8; font-size: .9rem; }
    .risk-pill { display: inline-block; border-radius: 99px; padding: 7px 13px; font-weight: 800; font-size: .8rem; margin-top: 12px; }
    .risk-low { background: rgba(34,197,139,.15); border: 1px solid rgba(34,197,139,.4); color: #6ce7b8; }
    .risk-mid { background: rgba(255,190,70,.14); border: 1px solid rgba(255,190,70,.4); color: #ffd27b; }
    .risk-high { background: rgba(255,104,122,.14); border: 1px solid rgba(255,104,122,.4); color: #ff9eaa; }
    .footer { color: #718ba8; text-align: center; font-size: .78rem; padding-top: 24px; }
    [data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "gradient_boosting_model.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    feature_columns = list(model.feature_names_in_)
except Exception as error:
    st.error("The model could not be loaded. Check that gradient_boosting_model.joblib is beside app.py.")
    st.exception(error)
    st.stop()

# Hero header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine Learning Fundamentals · Case Study 31</div>
      <div class="hero-title">Motor Claim Predictor</div>
      <div class="hero-sub">Estimate the probability of a motor insurance claim in the next year using driver, vehicle, policy and location details.</div>
      <div class="hero-chip">✦ Gradient Boosting · Indian Motor Insurance</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info("Student project demonstration using an illustrative dataset. This estimate is not an actual insurance decision, premium quote or guarantee.")

BRANDS = ["Maruti Suzuki", "Hyundai", "Tata", "Mahindra", "Toyota", "Honda", "Kia", "Renault", "MG", "Skoda", "Force Motors", "Mercedes-Benz", "Jeep", "Isuzu"]
VEHICLE_TYPES = ["Hatchback", "MUV", "SUV", "Sedan", "Sports/Luxury"]
FUEL_TYPES = ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Nagpur", "Indore", "Patna", "Imphal", "Shillong"]
# Region is set from the city (same mapping as the training data)
CITY_REGION = {
    "Mumbai": "West", "Pune": "West", "Ahmedabad": "West", "Nagpur": "West",
    "Delhi": "North", "Jaipur": "North", "Lucknow": "North",
    "Bengaluru": "South", "Chennai": "South", "Hyderabad": "South",
    "Kolkata": "East", "Patna": "East",
    "Indore": "Central",
    "Shillong": "North-East", "Imphal": "North-East",
}

st.markdown('<div class="section-heading">Enter policy details</div><div class="section-note">Fill in the information below, then run the prediction.</div>', unsafe_allow_html=True)

with st.form("claim_form"):
    with st.container(border=True):
        st.markdown("<div class='section-heading'>① Driver information</div><div class='section-note'>Basic details about the policyholder.</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            driver_age = st.number_input("Driver age", min_value=18, max_value=75, value=30, step=1)
        with c2:
            experience = st.number_input("Driving experience (years)", min_value=0, max_value=50, value=8, step=1)

    with st.container(border=True):
        st.markdown("<div class='section-heading'>② Vehicle information</div><div class='section-note'>Choose the vehicle details used by the prediction model.</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox("Vehicle brand", BRANDS)
            vehicle_type = st.selectbox("Vehicle type", VEHICLE_TYPES)
        with c2:
            fuel = st.selectbox("Fuel type", FUEL_TYPES)
            vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=12, value=4, step=1)
        with c3:
            engine_cc = st.number_input("Engine capacity (cc)", min_value=0, max_value=4000, value=1500, step=50, help="Ignored for electric vehicles (they have no engine cc).")
            annual_km = st.number_input("Annual distance (km)", min_value=2000, max_value=33100, value=11000, step=500)

    with st.container(border=True):
        st.markdown("<div class='section-heading'>③ Policy information</div><div class='section-note'>Previous claim history and no-claim bonus.</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            previous_claims = st.number_input("Previous claims", min_value=0, max_value=3, value=0, step=1)
        with c2:
            ncb = st.number_input("No-claim bonus (%)", min_value=0, max_value=50, value=20, step=5)

    with st.container(border=True):
        st.markdown("<div class='section-heading'>④ Location</div><div class='section-note'>Select the policyholder's city.</div>", unsafe_allow_html=True)
        city = st.selectbox("City", CITIES)
        st.caption("The region (West, South, North, East, Central or North-East) is set automatically from the city.")

    submitted = st.form_submit_button("✦  Predict next-year claim", use_container_width=True)

# Combinations that never occur in the training data are blocked, because the model would only be guessing.
input_errors = []
if submitted:
    if experience > driver_age - 18:
        input_errors.append("Driving experience cannot be more than (driver age - 18) years. Please correct the age or the experience.")
    if previous_claims > 0 and ncb > 0:
        input_errors.append("A policy with previous claims has 0% no-claim bonus in the training data. Set the no-claim bonus to 0, or set previous claims to 0.")
    if fuel != "Electric" and engine_cc < 800:
        input_errors.append("Petrol, diesel, CNG and hybrid vehicles have an engine of at least 800 cc. Please correct the engine capacity.")
    for message in input_errors:
        st.error(message)

if submitted and not input_errors:
    # Match the rare-category grouping used during model preparation.
    model_brand = "Other" if brand in ["Force Motors", "Mercedes-Benz", "Jeep", "Isuzu"] else brand
    model_city = "Other" if city in ["Imphal", "Shillong"] else city

    input_row = pd.DataFrame([{
        "driver_age": driver_age,
        "driving_experience_yrs": experience,
        "vehicle_brand": model_brand,
        "vehicle_type": vehicle_type,
        "fuel_type": fuel,
        "vehicle_age_yrs": vehicle_age,
        # electric vehicles have engine_cc = 0 in the training data
        "engine_cc": 0 if fuel == "Electric" else engine_cc,
        "city": model_city,
        "region": CITY_REGION[city],
        "annual_km": annual_km,
        "previous_claims": previous_claims,
        "ncb_percent": ncb,
    }])

    # Build the same one-hot columns used during training.
    # Do not call get_dummies() on a single row: with drop_first=True,
    # pandas would treat that row's only category as the baseline and drop it.
    encoded = input_row[[
        "driver_age", "driving_experience_yrs", "vehicle_age_yrs",
        "engine_cc", "annual_km", "previous_claims", "ncb_percent"
    ]].copy()

    categorical_columns = [
        "vehicle_brand", "vehicle_type", "fuel_type", "city", "region"
    ]
    for column in categorical_columns:
        value = str(input_row.iloc[0][column])
        for feature in feature_columns:
            prefix = column + "_"
            if feature.startswith(prefix):
                category = feature[len(prefix):]
                encoded[feature] = int(value == category)

    # Match the exact feature order and names expected by the trained model.
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    try:
        probability = float(model.predict_proba(encoded)[0][1])
        if probability < 0.08:
            risk_label, risk_class = "Lower estimated risk", "risk-low"
        elif probability < 0.18:
            risk_label, risk_class = "Moderate estimated risk", "risk-mid"
        else:
            risk_label, risk_class = "Higher estimated risk", "risk-high"

        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-label">Estimated next-year claim probability</div>
              <div class="result-number">{probability * 100:.2f}%</div>
              <div class="result-caption">Probability estimated by the saved Gradient Boosting model.</div>
              <div class="risk-pill {risk_class}">{risk_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption("Risk bands: below 8% = lower, 8% to 18% = moderate, above 18% = higher. These cut-offs are roughly the 50th and 90th percentiles of the model's scores on the test data (the Low / Medium / High bands in the notebook). They are display bands for this student demonstration, not official underwriting categories.")
        with st.expander("View the prepared model input"):
            st.dataframe(encoded, use_container_width=True)
    except Exception as error:
        st.error("Prediction failed. Please check the entered details and model file.")
        st.exception(error)

st.markdown(
    "<div class='footer'>MOTOR CLAIM PREDICTOR · CASE STUDY 31 · GRADIENT BOOSTING<br>Educational demonstration only — not a real insurance underwriting tool.</div>",
    unsafe_allow_html=True,
)
