import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load models and scaler
scaler = joblib.load("scaler.pkl")
log_reg = joblib.load("logistic_regression.pkl")
rf = joblib.load("random_forest.pkl")
xgb = joblib.load("xgboost.pkl")

# Initialize session state for storing results
if 'risk_results' not in st.session_state:
    st.session_state.risk_results = None

# Page Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Risk Assessment", "Results & Risk Analysis", "Preventive Recommendations", "Dashboard"])

if page == "Home":
    st.title("Welcome to the Chronic Disease Risk Calculator")
    st.write("This tool helps assess your risk for chronic diseases based on various health factors.")

elif page == "Risk Assessment":
    st.title("Chronic Disease Risk Calculator")
    
    # User Inputs
    age = st.number_input("Age", min_value=20, max_value=100, value=50)
    sysBP = st.number_input("Systolic Blood Pressure", min_value=80, max_value=200, value=120)
    diaBP = st.number_input("Diastolic Blood Pressure", min_value=50, max_value=130, value=80)
    BMI = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=50.0, value=25.0)
    totChol = st.number_input("Total Cholesterol", min_value=100, max_value=400, value=200)
    glucose = st.number_input("Glucose", min_value=50, max_value=300, value=100)
    
    # Default feature values
    currentSmoker = 0
    BPMeds = 0
    cigsPerDay = 0
    diabetes = 0
    education = 1
    heartRate = 70
    male = 0
    prevalentHyp = 0
    prevalentStroke = 0
    
    # Prepare input data
    input_data = pd.DataFrame({
        "male": [male], "age": [age], "education": [education],
        "currentSmoker": [currentSmoker], "cigsPerDay": [cigsPerDay], "BPMeds": [BPMeds],
        "prevalentStroke": [prevalentStroke], "prevalentHyp": [prevalentHyp], "diabetes": [diabetes],
        "totChol": [totChol], "sysBP": [sysBP], "diaBP": [diaBP], "BMI": [BMI], "heartRate": [heartRate], "glucose": [glucose]
    })
    
    trained_columns = ["male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]
    input_data = input_data[trained_columns]
    
    if st.button("Calculate Risk"):
        input_data_scaled = scaler.transform(input_data)
        log_reg_pred = log_reg.predict_proba(input_data_scaled)[0][1] * 100
        rf_pred = rf.predict(input_data_scaled)[0] * 100
        xgb_pred = xgb.predict_proba(input_data_scaled)[0][1] * 100
        avg_risk = np.mean([log_reg_pred, rf_pred, xgb_pred])
        
        def categorize_risk(risk):
            return "Mild Risk" if risk < 33 else "Moderate Risk" if risk < 67 else "High Risk"
        
        risk_category = categorize_risk(avg_risk)
        st.session_state.risk_results = (avg_risk, risk_category)
        
        st.write(f"### Predicted Average Risk: {avg_risk:.2f}%")
        st.write(f"Risk Category: {risk_category}")
        
        if risk_category == "High Risk":
            st.error("⚠️ High Risk: Please consult a doctor.")
        elif risk_category == "Moderate Risk":
            st.warning("⚠️ Moderate Risk: Consider monitoring your health more closely.")
        else:
            st.success("✅ Mild Risk: Maintain a healthy lifestyle.")

elif page == "Results & Risk Analysis":
    st.title("Results & Risk Analysis")
    if st.session_state.risk_results:
        avg_risk, risk_category = st.session_state.risk_results
        st.write(f"### Your Risk Score: {avg_risk:.2f}%")
        st.write(f"Risk Category: {risk_category}")
    else:
        st.warning("No assessment has been performed yet. Please go to the Risk Assessment page first.")

elif page == "Preventive Recommendations":
    st.title("Preventive Recommendations")
    if st.session_state.risk_results:
        _, risk_category = st.session_state.risk_results
        if risk_category == "High Risk":
            st.error("- Consult a doctor immediately.\n- Follow a strict diet and exercise plan.\n- Regularly monitor your blood pressure and glucose levels.")
        elif risk_category == "Moderate Risk":
            st.warning("- Maintain a balanced diet.\n- Engage in regular physical activity.\n- Monitor your health parameters regularly.")
        else:
            st.success("- Continue a healthy lifestyle.\n- Keep a balanced diet and exercise routine.\n- Regular checkups to maintain good health.")
    else:
        st.warning("No assessment has been performed yet.")

elif page == "Dashboard":
    st.title("Dashboard")
    if st.session_state.risk_results:
        avg_risk, risk_category = st.session_state.risk_results
        
        fig, ax = plt.subplots()
        categories = ["Mild Risk", "Moderate Risk", "High Risk"]
        values = [33, 34, 33]  # Placeholder values
        colors = ['green' if risk_category == "Mild Risk" else 'orange' if risk_category == "Moderate Risk" else 'red']
        ax.bar(categories, values, color=colors)
        
        ax.set_title("Risk Level Distribution")
        ax.set_ylabel("Risk Percentage")
        st.pyplot(fig)
    else:
        st.warning("No assessment has been performed yet.")
