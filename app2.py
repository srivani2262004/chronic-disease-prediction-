import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load models and scaler
scaler = joblib.load("scaler.pkl")
log_reg = joblib.load("logistic_regression.pkl")
rf = joblib.load("random_forest.pkl")
xgb = joblib.load("xgboost.pkl")

# Streamlit UI
st.title("Chronic Disease Risk Calculator")

# User Inputs
age = st.number_input("Age", min_value=20, max_value=100, value=50)
sysBP = st.number_input("Systolic Blood Pressure", min_value=80, max_value=200, value=120)
diaBP = st.number_input("Diastolic Blood Pressure", min_value=50, max_value=130, value=80)
BMI = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=50.0, value=25.0)
totChol = st.number_input("Total Cholesterol", min_value=100, max_value=400, value=200)
glucose = st.number_input("Glucose", min_value=50, max_value=300, value=100)

# Optional: Handle missing or default features
currentSmoker = 0  # Assuming no smoking
BPMeds = 0         # Assuming no blood pressure medication
cigsPerDay = 0     # Assuming no cigarettes per day
diabetes = 0       # Assuming no diabetes
education = 1      # Assuming some education (this could be modified)

# Include all features used during training
heartRate = 70      # Set default heart rate (you could adjust based on the dataset)
male = 0            # Assuming female (or 1 if male is applicable)
prevalentHyp = 0    # Assuming no prevalent hypertension
prevalentStroke = 0 # Assuming no prevalent stroke

# Prepare input data for prediction (ensuring the correct order of features)
input_data = pd.DataFrame({
    "male": [male],
    "age": [age],
    "education": [education],
    "currentSmoker": [currentSmoker],
    "cigsPerDay": [cigsPerDay],
    "BPMeds": [BPMeds],
    "prevalentStroke": [prevalentStroke],
    "prevalentHyp": [prevalentHyp],
    "diabetes": [diabetes],
    "totChol": [totChol],
    "sysBP": [sysBP],
    "diaBP": [diaBP],
    "BMI": [BMI],
    "heartRate": [heartRate],
    "glucose": [glucose]
})

# Ensure the columns are in the same order as the model was trained
trained_columns = [
    "male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds", 
    "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP", "diaBP", 
    "BMI", "heartRate", "glucose"
]

# Reorder the columns to match the model's expected order
input_data = input_data[trained_columns]

# Predict risk when button is pressed
if st.button("Calculate Risk"):
    # Scale the input data using the scaler
    input_data_scaled = scaler.transform(input_data)

    # Get predictions from different models
    log_reg_pred = log_reg.predict_proba(input_data_scaled)[0][1]*100  # Probability of class 1
    rf_pred = rf.predict(input_data_scaled)[0]*100
    xgb_pred = xgb.predict_proba(input_data_scaled)[0][1]*100
    avg_risk = np.mean([log_reg_pred,rf_pred, xgb_pred])

# Categorize risk
    def categorize_risk(risk_percentage):
        if risk_percentage < 33:
            return "Mild Risk"
        elif 33 <= risk_percentage < 67:
            return "Moderate Risk"
        else:
            return "High Risk"

# Determine the category
    avg_risk_category = categorize_risk(avg_risk)

# Display results
    st.write(f"### Predicted Average Risk: {avg_risk:.2f}%")
    st.write(f"Risk Category: {avg_risk_category}")

    if avg_risk_category == "High Risk":
        st.error("⚠️ High Risk: Please consult a doctor.")
    elif avg_risk_category == "Moderate Risk":
        st.warning("⚠️ Moderate Risk: Consider monitoring your health more closely.")
    else:
        st.success("✅ Mild Risk: Maintain a healthy lifestyle.")



    

