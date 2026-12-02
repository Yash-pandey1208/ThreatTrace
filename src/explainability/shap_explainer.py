
"""
ThreatTrace-129
SHAP Explainability Module

Provides local and global explanations for the
trained XGBoost network intrusion detection models.
"""

import numpy as np
import pandas as pd
import shap


def create_explainer(model):
    """
    Create a SHAP TreeExplainer for a trained XGBoost model.

    Parameters:
        model: Trained XGBoost model or Booster.

    Returns:
        SHAP TreeExplainer object.
    """
    return shap.TreeExplainer(model)


def explain_prediction(
    model,
    input_data,
    feature_names=None,
    class_index=None
):
    """
    Explain an individual network traffic prediction.

    Parameters:
        model: Trained XGBoost model.
        input_data: DataFrame containing one network flow.
        feature_names: Names of input features.
        class_index: Class index for multiclass models.

    Returns:
        DataFrame containing feature contributions.
    """

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    if len(input_data) != 1:
        raise ValueError("Please provide exactly one network flow.")

    if feature_names is not None:
        missing = [
            name for name in feature_names
            if name not in input_data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        input_data = input_data.loc[:, feature_names]

    explainer = create_explainer(model)

    shap_values = explainer.shap_values(input_data)

    # Handle multiclass SHAP output.
    if isinstance(shap_values, list):
        selected_class = (
            class_index
            if class_index is not None
            else len(shap_values) - 1
        )

        contributions = np.asarray(
            shap_values[selected_class]
        )[0]

    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            selected_class = (
                class_index
                if class_index is not None
                else shap_values.shape[2] - 1
            )

            contributions = shap_values[0, :, selected_class]

        elif shap_values.ndim == 2:
            contributions = shap_values[0]

        else:
            contributions = shap_values.reshape(-1)

    names = list(input_data.columns)

    if len(contributions) != len(names):
        raise ValueError(
            "Number of SHAP values does not match input features."
        )

    explanation = pd.DataFrame({
        "Feature": names,
        "Feature Value": input_data.iloc[0].values,
        "SHAP Value": contributions
    })

    explanation["Absolute Impact"] = (
        explanation["SHAP Value"].abs()
    )

    explanation = explanation.sort_values(
        by="Absolute Impact",
        ascending=False
    ).reset_index(drop=True)

    return explanation


def get_global_feature_importance(
    model,
    input_data,
    feature_names=None,
    max_samples=500
):
    """
    Calculate global feature importance using SHAP.

    Uses mean absolute SHAP values across network flows.

    Parameters:
        model: Trained XGBoost model.
        input_data: DataFrame containing network traffic.
        feature_names: Expected feature order.
        max_samples: Maximum number of rows to explain.

    Returns:
        DataFrame sorted by SHAP importance.
    """

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    if feature_names is not None:
        missing = [
            name for name in feature_names
            if name not in input_data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        input_data = input_data.loc[:, feature_names]

    sample = input_data.head(max_samples)

    explainer = create_explainer(model)

    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        class_values = [
            np.asarray(values)
            for values in shap_values
        ]

        importance = np.mean(
            np.stack([
                np.mean(np.abs(values), axis=0)
                for values in class_values
            ]),
            axis=0
        )

    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            importance = np.mean(
                np.abs(shap_values),
                axis=(0, 2)
            )

        elif shap_values.ndim == 2:
            importance = np.mean(
                np.abs(shap_values),
                axis=0
            )

        else:
            raise ValueError(
                "Unexpected SHAP output dimensions."
            )

    result = pd.DataFrame({
        "Feature": sample.columns,
        "SHAP Importance": importance
    })

    result = result.sort_values(
        by="SHAP Importance",
        ascending=False
    ).reset_index(drop=True)

    return result


def get_top_features(explanation, top_n=10):
    """
    Return the most influential features.
    """

    if explanation.empty:
        return explanation

    return explanation.head(top_n)
