from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "knn_customer_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    encoder = joblib.load(MODEL_DIR / "gender_encoder.pkl")
    return model, scaler, encoder


st.set_page_config(
    page_title="Customer Segmentation",
    page_icon=":busts_in_silhouette:",
    layout="wide",
)
st.title("Customer Segmentation using K-NN")

model, scaler, encoder = load_artifacts()

gender = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", min_value=18, max_value=70, value=30)
income = st.number_input(
    "Annual Income",
    min_value=10_000,
    max_value=200_000,
    value=50_000,
    step=1_000,
)
score = st.number_input(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=75,
)

if st.button("Predict", type="primary"):
    customer = pd.DataFrame(
        [[gender, age, income, score]],
        columns=[
            "Gender",
            "Age",
            "Annual_Income",
            "Spending_Score",
        ],
    )
    customer["Gender"] = encoder.transform(customer["Gender"])
    customer_scaled = scaler.transform(customer)
    result = int(model.predict(customer_scaled)[0])

    segments = {
        0: "Low Value Customer",
        1: "Medium Value Customer",
        2: "High Value Customer",
    }
    st.success(segments.get(result, "Unknown Segment"))