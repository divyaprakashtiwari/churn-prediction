import pandas as pd
from src.predict import predict_one, predict_many, THRESHOLD
from src.recommend import risk_level, recommend

HIGH = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7, "TotalCharges": 191.4,
}
LOW = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
    "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 65.0, "TotalCharges": 3900.0,
}


def test_probability_in_range():
    prob, _ = predict_one(HIGH)
    assert 0.0 <= prob <= 1.0


def test_high_risk_customer_scores_higher_than_low_risk():
    p_high, _ = predict_one(HIGH)
    p_low, _ = predict_one(LOW)
    assert p_high > p_low


def test_decision_threshold_is_applied():
    p_high, churn_high = predict_one(HIGH)
    p_low, churn_low = predict_one(LOW)
    assert churn_high == (p_high >= THRESHOLD)
    assert churn_low == (p_low >= THRESHOLD)
    assert churn_high is True or churn_high == True
    assert not churn_low


def test_batch_prediction_shape():
    df = pd.DataFrame([HIGH, LOW])
    probs, flags = predict_many(df)
    assert len(probs) == 2 and len(flags) == 2


def test_risk_level_boundaries():
    assert risk_level(0.10) == "Low"
    assert risk_level(0.45) == "Medium"
    assert risk_level(0.80) == "High"


def test_recommendations_are_relevant():
    assert any("1-year" in a for a in recommend(HIGH, 0.8))
    assert recommend(LOW, 0.05) == ["No action needed. Keep the customer happy with regular service."]