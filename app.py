import numpy as np
import pickle
import streamlit as st
import plotly.express as px
import time

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load model and scaler
@st.cache_resource
def load_model():
    with open("fraud_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# App title
st.title("💳 Credit Card Fraud Detection System")
st.markdown(
    "This machine learning application predicts whether a credit card transaction "
    "is **legitimate or fraudulent** based on transaction features."
)

# Input section
st.header(" Transaction Input")

st.markdown(
    "Enter **30 numerical feature values** (comma-separated) representing a transaction."
)

example = "0.0,-1.359807,1.191857,-1.358354,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,149.62"

input_data = st.text_area(
    "Transaction Features",
    value=example,
    height=120
)

# Analyze button
if st.button("Analyze Transaction"):
    try:
        values = [float(x.strip()) for x in input_data.split(",")]

        if len(values) != 30:
            st.error(" Please enter exactly 30 numerical values.")
        else:
            features = np.array(values).reshape(1, -1)
            features_scaled = scaler.transform(features)

            with st.spinner("Analyzing transaction..."):
                time.sleep(1)

            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0]

            # Result
            if prediction == 0:
                st.success(
                    f" Legitimate Transaction\n\n"
                    f"Confidence: {probability[0] * 100:.2f}%"
                )
            else:
                st.error(
                    f" Fraudulent Transaction Detected!\n\n"
                    f"Confidence: {probability[1] * 100:.2f}%"
                )

            # Probability chart
            prob_df = {
                "Class": ["Legitimate", "Fraudulent"],
                "Probability": [probability[0], probability[1]]
            }

            fig = px.bar(
                prob_df,
                x="Class",
                y="Probability",
                color="Class",
                text_auto=True,
                title="Prediction Probability Distribution"
            )
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

    except ValueError:
        st.error(" Invalid input. Please enter only numerical values.")

# Footer
st.markdown("---")
st.markdown(
    "**Note:** This is a demonstration ML application. "
    "In real-world systems, additional security layers and real-time monitoring are used."
)
