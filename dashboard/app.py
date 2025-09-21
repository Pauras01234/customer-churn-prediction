import pandas as pd
import joblib
import streamlit as st

# Load trained model + scaler
model = joblib.load("models/churn_model.joblib")
scaler = joblib.load("models/preprocessor.joblib")

st.title("📊 Customer Churn Prediction App")

# Collect all 19 features from user
state = st.number_input("State (numeric)", min_value=0, max_value=50, value=0)
account_length = st.number_input("Account Length", min_value=1, max_value=300, value=100)
area_code = st.number_input("Area Code", min_value=100, max_value=999, value=415)
intl_plan = st.selectbox("International Plan", [0, 1])
vmail_plan = st.selectbox("Voice Mail Plan", [0, 1])
num_vmail_msgs = st.number_input("Number of Voice Mail Messages", min_value=0, value=0)

total_day_minutes = st.number_input("Total Day Minutes", min_value=0.0, value=150.0)
total_day_calls = st.number_input("Total Day Calls", min_value=0, value=100)
total_day_charge = st.number_input("Total Day Charge", min_value=0.0, value=25.0)

total_eve_minutes = st.number_input("Total Evening Minutes", min_value=0.0, value=150.0)
total_eve_calls = st.number_input("Total Evening Calls", min_value=0, value=100)
total_eve_charge = st.number_input("Total Evening Charge", min_value=0.0, value=20.0)

total_night_minutes = st.number_input("Total Night Minutes", min_value=0.0, value=150.0)
total_night_calls = st.number_input("Total Night Calls", min_value=0, value=100)
total_night_charge = st.number_input("Total Night Charge", min_value=0.0, value=10.0)

total_intl_minutes = st.number_input("Total International Minutes", min_value=0.0, value=10.0)
total_intl_calls = st.number_input("Total International Calls", min_value=0, value=3)
total_intl_charge = st.number_input("Total International Charge", min_value=0.0, value=2.7)

cust_serv_calls = st.number_input("Customer Service Calls", min_value=0, value=1)

# Pack into dictionary
input_data = {
    "State": state,
    "Account length": account_length,
    "Area code": area_code,
    "International plan": intl_plan,
    "Voice mail plan": vmail_plan,
    "Number vmail messages": num_vmail_msgs,
    "Total day minutes": total_day_minutes,
    "Total day calls": total_day_calls,
    "Total day charge": total_day_charge,
    "Total eve minutes": total_eve_minutes,
    "Total eve calls": total_eve_calls,
    "Total eve charge": total_eve_charge,
    "Total night minutes": total_night_minutes,
    "Total night calls": total_night_calls,
    "Total night charge": total_night_charge,
    "Total intl minutes": total_intl_minutes,
    "Total intl calls": total_intl_calls,
    "Total intl charge": total_intl_charge,
    "Customer service calls": cust_serv_calls,
}

# Convert to DataFrame
X = pd.DataFrame([input_data])

# Scale
X_scaled = scaler.transform(X)

# Predict
if st.button("Predict Churn"):
    prediction = model.predict(X_scaled)[0]
    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")
