import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load dataset
data_path = "framingham.csv"
df = pd.read_csv(data_path)

# Simple risk estimation using logistic regression (or basic probability)
def calculate_risk(input_data):
    # Placeholder: Simple mean-based probability (replace with a trained model for better accuracy)
    risk_factors = ["age", "sysBP", "diaBP", "BMI", "totChol", "glucose"]
    mean_values = df[risk_factors].mean()
    risk_score = sum((input_data[f] / mean_values[f]) for f in risk_factors) / len(risk_factors)
    return min(1, max(0, risk_score / 3))  # Normalize risk between 0 and 1

# Streamlit UI
st.title("Chronic Disease Risk Calculator")

# User Inputs
age = st.number_input("Age", min_value=20, max_value=100, value=50)
sysBP = st.number_input("Systolic Blood Pressure", min_value=80, max_value=200, value=120)
diaBP = st.number_input("Diastolic Blood Pressure", min_value=50, max_value=130, value=80)
BMI = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=50.0, value=25.0)
totChol = st.number_input("Total Cholesterol", min_value=100, max_value=400, value=200)
glucose = st.number_input("Glucose", min_value=50, max_value=300, value=100)

if st.button("Calculate Risk"):
    input_data = {"age": age, "sysBP": sysBP, "diaBP": diaBP, "BMI": BMI, "totChol": totChol, "glucose": glucose}
    risk = calculate_risk(input_data)
    st.write(f"Estimated Risk Score: {risk * 100:.2f}%")
