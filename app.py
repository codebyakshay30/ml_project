import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Motor Claim Predictor", page_icon="🚗", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "gradient_boosting_model.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    feature_columns = list(model.feature_names_in_)
except Exception as error:
    st.error("The model could not be loaded. Check that the model file is beside app.py.")
    st.exception(error)
    st.stop()

st.title("🚗 Motor Claim Predictor")
st.write("Enter the driver, vehicle, policy and location details to estimate the chance of a motor insurance claim in the next year.")
st.info("Student project demonstration. The model was trained on an illustrative dataset and its prediction is not an actual insurance decision or guarantee.")

BRANDS = ["Maruti Suzuki", "Hyundai", "Tata", "Mahindra", "Toyota", "Honda", "Kia", "Renault", "MG", "Skoda", "Force Motors", "Mercedes-Benz", "Jeep", "Isuzu"]
VEHICLE_TYPES = ["Hatchback", "MUV", "SUV", "Sedan", "Sports/Luxury"]
FUEL_TYPES = ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Nagpur", "Indore", "Patna", "Imphal", "Shillong"]
REGIONS = ["West", "South", "North", "East", "Central", "North-East"]

with st.form("claim_form"):
    st.subheader("Driver details")
    c1, c2 = st.columns(2)
    with c1:
        driver_age = st.number_input("Driver age", min_value=18, max_value=75, value=30, step=1)
    with c2:
        experience = st.number_input("Driving experience (years)", min_value=0, max_value=50, value=8, step=1)

    st.subheader("Vehicle details")
    c1, c2 = st.columns(2)
    with c1:
        brand = st.selectbox("Vehicle brand", BRANDS)
        vehicle_type = st.selectbox("Vehicle type", VEHICLE_TYPES)
        fuel = st.selectbox("Fuel type", FUEL_TYPES)
        vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=12, value=4, step=1)
    with c2:
        engine_cc = st.number_input("Engine capacity (cc)", min_value=0, max_value=4000, value=1500, step=50)
        annual_km = st.number_input("Annual distance (km)", min_value=2000, max_value=33100, value=11000, step=500)

    st.subheader("Policy details")
    c1, c2 = st.columns(2)
    with c1:
        previous_claims = st.number_input("Previous claims", min_value=0, max_value=3, value=0, step=1)
    with c2:
        ncb = st.number_input("No-claim bonus (%)", min_value=0, max_value=50, value=20, step=5)

    st.subheader("Location")
    c1, c2 = st.columns(2)
    with c1:
        city = st.selectbox("City", CITIES)
    with c2:
        region = st.selectbox("Region", REGIONS)

    submitted = st.form_submit_button("Predict next-year claim", use_container_width=True)

if submitted:
    # Apply the same rare-category grouping used with the training data.
    if brand in ["Force Motors", "Mercedes-Benz", "Jeep", "Isuzu"]:
        brand = "Other"
    if city in ["Imphal", "Shillong"]:
        city = "Other"

    input_row = pd.DataFrame([{
        "driver_age": driver_age,
        "driving_experience_yrs": experience,
        "vehicle_brand": brand,
        "vehicle_type": vehicle_type,
        "fuel_type": fuel,
        "vehicle_age_yrs": vehicle_age,
        "engine_cc": engine_cc if engine_cc > 0 else 1500.0,
        "city": city,
        "region": region,
        "annual_km": annual_km if annual_km > 0 else 11000.0,
        "previous_claims": previous_claims,
        "ncb_percent": ncb,
    }])

    encoded = pd.get_dummies(
        input_row,
        columns=["vehicle_brand", "vehicle_type", "fuel_type", "city", "region"],
        drop_first=True,
        dtype=int,
    )
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    try:
        probability = float(model.predict_proba(encoded)[0][1])
        st.subheader("Prediction result")
        st.metric("Estimated chance of a claim next year", f"{probability * 100:.2f}%")
        st.progress(min(max(probability, 0.0), 1.0))
        if probability >= 0.5:
            st.warning("The model's classification at a 0.50 threshold is: Claim")
        else:
            st.success("The model's classification at a 0.50 threshold is: No claim")
        st.caption("This is a model estimate based on the entered details, not a guaranteed future outcome.")
        with st.expander("See the prepared model input"):
            st.dataframe(encoded, use_container_width=True)
    except Exception as error:
        st.error("Prediction failed. Please check the inputs and model file.")
        st.exception(error)

st.divider()
st.caption("Machine Learning Fundamentals | Case Study 31 | Motor Claim Predictor")
