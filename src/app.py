import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌱", layout="centered")

model = joblib.load("models/crop_model.pkl")
le = joblib.load("models/label_encoder.pkl")

st.title("🌱 Smart Crop Recommendation System")
st.write("Enter soil nutrient levels and local climate measurements to get the best crop recommendation.")

col1, col2 = st.columns(2)

with col1:
    nitrogen = st.number_input("Nitrogen (N) ratio", min_value=0.0, max_value=200.0, value=90.0)
    phosphorus = st.number_input("Phosphorus (P) ratio", min_value=0.0, max_value=200.0, value=42.0)
    potassium = st.number_input("Potassium (K) ratio", min_value=0.0, max_value=250.0, value=43.0)
    ph = st.slider("Soil pH level", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=21.0)
    humidity = st.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=82.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=400.0, value=202.0)

if st.button("Predict Suitable Crop", type="primary"):
    input_data = pd.DataFrame(
        [[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]],
        columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    )
    prediction_idx = model.predict(input_data)[0]
    predicted_crop = le.inverse_transform([prediction_idx])[0]

    st.success(f"### Recommended Crop: **{predicted_crop.upper()}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_data)[0]
        top3_idx = np.argsort(probs)[::-1][:3]
        st.write("**Top 3 Confidence Scores:**")
        for idx in top3_idx:
            st.write(f"- **{le.classes_[idx].capitalize()}**: {probs[idx]*100:.2f}%")