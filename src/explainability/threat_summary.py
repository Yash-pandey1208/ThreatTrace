
def generate_threat_summary(
    prediction,
    confidence=None,
    top_features=None
):
    """
    Generate a readable summary of a network threat prediction.

    Parameters:
        prediction: Predicted class label
        confidence: Prediction confidence (0 to 1 or percentage)
        top_features: DataFrame containing important SHAP features

    Returns:
        Dictionary containing threat details
    """

    label = str(prediction).strip()

    if label.upper() == "BENIGN":
        threat_level = "Low"
        description = "The network traffic appears normal."
        recommendation = "Continue monitoring network activity."

    else:
        threat_level = "High"
        description = (
            f"Potential malicious network activity detected: {label}."
        )
        recommendation = (
            "Investigate the source and destination IP addresses, "
            "review network logs, and apply appropriate security controls."
        )

    if confidence is not None:
        confidence = float(confidence)

        # Accept either decimal confidence or percentage
        if confidence <= 1:
            confidence *= 100

        confidence = max(0, min(confidence, 100))

    feature_details = []

    if top_features is not None and not top_features.empty:
        for _, row in top_features.head(5).iterrows():
            feature_details.append({
                "feature": str(row["Feature"]),
                "impact": float(row["SHAP Value"])
            })

    return {
        "prediction": label,
        "threat_level": threat_level,
        "confidence": confidence,
        "description": description,
        "recommendation": recommendation,
        "important_features": feature_details
    }
