import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

from src.predict import predict_one, predict_many, THRESHOLD, INFO
from src.recommend import risk_level, recommend

ROOT = Path(__file__).parent
st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Telecom Customer Churn Predictor")
st.caption(f"Model: {INFO['model']} | Decision threshold: {THRESHOLD:.2f} | Educational project")

tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Model Comparison", "Insights", "Batch"])

# ---------------- Predict ----------------
with tab1:
    with st.sidebar:
        st.header("Customer details")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        sec = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        protect = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0)
        total = st.number_input("Total charges ($)", 0.0, 9000.0, float(monthly * max(tenure, 1)))

    row = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
        "InternetService": internet, "OnlineSecurity": sec, "OnlineBackup": backup,
        "DeviceProtection": protect, "TechSupport": support, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }

    prob, churn = predict_one(row)
    level = risk_level(prob)

    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number={"suffix": "%"}, title={"text": "Churn probability"},
            gauge={"axis": {"range": [0, 100]},
                   "steps": [{"range": [0, 30], "color": "#c8e6c9"},
                             {"range": [30, 60], "color": "#fff9c4"},
                             {"range": [60, 100], "color": "#ffcdd2"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "value": THRESHOLD * 100}}))
        fig.update_layout(height=320, margin=dict(t=60, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader(f"Risk level: {level}")
        st.write("Prediction: **Likely to churn**" if churn else "Prediction: **Likely to stay**")
        st.subheader("Recommended retention actions")
        for a in recommend(row, prob):
            st.write(f"- {a}")

# ---------------- Model comparison ----------------
with tab2:
    st.subheader("Cross-validation comparison (training data)")
    st.dataframe(pd.read_csv(ROOT / "results" / "model_comparison.csv"), use_container_width=True)
    st.subheader("Final test-set evaluation")
    st.image(str(ROOT / "results" / "evaluation.png"))

# ---------------- Insights ----------------
with tab3:
    st.subheader("Exploratory data analysis")
    st.image(str(ROOT / "results" / "eda_overview.png"))
    st.subheader("Key churn drivers (SHAP)")
    st.image(str(ROOT / "results" / "shap_summary.png"))

# ---------------- Batch ----------------
with tab4:
    st.subheader("Score many customers from a CSV")
    up = st.file_uploader("Upload a CSV with the Telco columns", type="csv")
    if up:
        data = pd.read_csv(up)
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
        feats = data.drop(columns=["customerID", "Churn"], errors="ignore")
        probs, flags = predict_many(feats)
        data["churn_probability"] = probs.round(3)
        data["predicted_churn"] = flags
        st.dataframe(data.head(50), use_container_width=True)
        st.download_button("Download results", data.to_csv(index=False), "churn_predictions.csv")