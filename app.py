import streamlit as st
import numpy as np
import pickle

st.set_page_config(page_title="Customer Intelligence", layout="centered")

st.title("💳 Customer Intelligence System")
st.markdown("### Segment customers and predict spending using Machine Learning")

st.write("---")

st.subheader("Enter Customer Details")

recency = st.number_input(
    "Recency (days since last purchase)",
    min_value=0,
    value=10
)

frequency = st.number_input(
    "Frequency (number of purchases)",
    min_value=0,
    value=5
)

st.write("---")

scaler = pickle.load(open('scaler.pkl', 'rb'))
kmeans = pickle.load(open('kmeans.pkl', 'rb'))
mlp_model = pickle.load(open('mlp_model.pkl', 'rb'))

if st.button("🔍 Predict"):

    input_data = np.array([[recency, frequency]])
    input_scaled = scaler.transform(input_data)

    cluster = kmeans.predict(input_scaled)[0]

    pred_log = mlp_model.predict(input_scaled)
    pred_spending = np.expm1(pred_log[0])

    if cluster == 0:
        segment = "Low Value Customer"
    elif cluster == 1:
        segment = "Mid Value Customer"
    else:
        segment = "High Value Customer"

    st.subheader("📊 Results")

    st.success(f"Customer Segment: {segment}")
    st.info(f"Predicted Spending: ₹{pred_spending:.2f}")

    st.write("---")

    st.markdown("### 📌 Explanation")
    st.write(
        "This prediction is based on customer purchase behavior using "
        "**Recency** and **Frequency**. The model estimates spending "
        "and assigns a segment for targeted business decisions."
    )