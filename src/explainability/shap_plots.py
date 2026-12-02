
import matplotlib.pyplot as plt


def plot_local_explanation(explanation, max_features=10):
    """
    Plot the top features influencing a single prediction.

    Parameters:
        explanation: DataFrame returned by explain_prediction()
        max_features: Maximum number of features to display

    Returns:
        Matplotlib figure
    """
    if explanation is None or explanation.empty:
        raise ValueError("No explanation data available.")

    data = explanation.head(max_features).sort_values(
        by="SHAP Value",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "red" if value > 0 else "steelblue"
        for value in data["SHAP Value"]
    ]

    ax.barh(
        data["Feature"],
        data["SHAP Value"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("SHAP Explanation - Individual Prediction")
    ax.set_xlabel("SHAP Value")
    ax.set_ylabel("Feature")

    fig.tight_layout()
    return fig


def plot_global_importance(importance, max_features=15):
    """
    Plot the most important features across multiple predictions.

    Parameters:
        importance: DataFrame returned by get_global_feature_importance()
        max_features: Maximum number of features to display

    Returns:
        Matplotlib figure
    """
    if importance is None or importance.empty:
        raise ValueError("No feature importance data available.")

    data = importance.head(max_features).sort_values(
        by="SHAP Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        data["Feature"],
        data["SHAP Importance"]
    )

    ax.set_title("Global SHAP Feature Importance")
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Feature")

    fig.tight_layout()
    return fig
