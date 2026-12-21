def risk_level(prob):
    if prob < 0.30:
        return "Low"
    if prob < 0.60:
        return "Medium"
    return "High"


def recommend(row, prob):
    """Rule-based retention actions from the main churn drivers."""
    actions = []
    if row["Contract"] == "Month-to-month":
        actions.append("Offer a discounted 1-year or 2-year plan.")
    if row["tenure"] <= 12:
        actions.append("Start an onboarding and loyalty programme for new customers.")
    if row["InternetService"] == "Fiber optic" and (
        row["OnlineSecurity"] == "No" or row["TechSupport"] == "No"
    ):
        actions.append("Offer a free trial of Online Security and Tech Support.")
    if row["PaymentMethod"] == "Electronic check":
        actions.append("Offer a small discount for switching to auto-pay.")
    if row["MonthlyCharges"] > 80:
        actions.append("Offer a bundle or loyalty discount on monthly charges.")
    if not actions:
        actions.append("No action needed. Keep the customer happy with regular service.")
    return actions