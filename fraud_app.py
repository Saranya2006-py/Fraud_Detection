import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("models/fraud_detection_model.pkl")

st.title("💳 Credit Card Fraud Detection Dashboard")

st.write(
"""
This application predicts whether a credit card transaction is **Fraudulent or Normal**
using a trained Machine Learning model.
"""
)

st.header("Enter Transaction Details")

# Load sample transaction button
if st.button("Load Sample Transaction"):
    st.session_state["inputs"] = [
        0.5, -0.3, 1.2, 0.1, -0.2, 0.4, 0.3, -0.5, 0.2, -0.1,
        0.6, -0.3, 0.1, -0.4, 0.2, 0.1, -0.2, 0.3, 0.1, 0.2,
        -0.1, 0.4, -0.2, 0.3, -0.1, 0.2, 0.1, -0.05, 120
    ]

# Initialize values if not loaded
if "inputs" not in st.session_state:
    st.session_state["inputs"] = [0.0] * 29

inputs = []

# Feature inputs
for i in range(28):
    val = st.number_input(
        f"V{i+1}",
        value=float(st.session_state["inputs"][i]),
        key=f"V{i+1}"
    )
    inputs.append(val)

# Amount input
amount = st.number_input(
    "Transaction Amount",
    value=float(st.session_state["inputs"][28]),
    key="Amount"
)

inputs.append(amount)

# Convert to numpy
input_data = np.array(inputs).reshape(1, -1)

# Prediction button
if st.button("Predict Transaction"):

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Transaction is Normal")

    st.subheader("Fraud Probability Score")

    st.write(f"Fraud Probability: **{probability:.2%}**")

    st.progress(float(probability))