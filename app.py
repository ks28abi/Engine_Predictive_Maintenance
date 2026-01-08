import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and threshold (threshold kept for reference)
model = joblib.load("models/gradient_boosting_model.pkl")
default_threshold = joblib.load("models/decision_threshold.pkl")

st.title("Engine Predictive Maintenance")

st.write(
    """
    This system estimates failure risk based on historical engine data
    """
)

st.write("### Enter engine sensor readings")

# User inputs
engine_rpm = st.number_input("Engine RPM", min_value=0.0)
lub_oil_pressure = st.number_input("Lub Oil Pressure")
fuel_pressure = st.number_input("Fuel Pressure")
coolant_pressure = st.number_input("Coolant Pressure")
lub_oil_temp = st.number_input("Lub Oil Temperature")
coolant_temp = st.number_input("Coolant Temperature")

if st.button("Predict"):
    input_df = pd.DataFrame([[
        engine_rpm,
        lub_oil_pressure,
        fuel_pressure,
        coolant_pressure,
        lub_oil_temp,
        coolant_temp
    ]], columns=[
        "engine_rpm",
        "lub_oil_pressure",
        "fuel_pressure",
        "coolant_pressure",
        "lub_oil_temp",
        "coolant_temp"
    ])

    prob = model.predict_proba(input_df)[0, 1]

    st.write(f"### Failure Probability: **{prob:.2f}**")

    # ---- Risk band logic (Option B) ----
    if prob < 0.35:
        st.success("Low Risk — Engine operating within historically safer conditions.")
    elif prob < 0.65:
        st.warning("Moderate Risk — Monitor engine and consider inspection.")
    else:
        st.error("High Risk — Inspection recommended to avoid potential failure.")

    st.caption(
        "Risk bands reflect historical failure patterns. "
        "Moderate and High risk do not imply immediate failure, "
        "but indicate increased likelihood based on past data."
    )
