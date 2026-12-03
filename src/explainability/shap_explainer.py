
"""
ThreatTrace SHAP Explainability Module.

Provides local and global SHAP explanations for XGBoost models.
"""

import numpy as np
import pandas as pd
import shap


def _calculate_shap_matrix(model, data, feature_names, class_index=1):
    """Calculate SHAP values and normalize their output shape."""

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data, columns=feature_names)

    if data.empty:
        raise ValueError("No records supplied for SHAP calculation.")

    if len(feature_names) != data.shape[1]:
        raise ValueError("Feature count does not match the model input.")

    if list(data.columns) != list(feature_names):
        data = data.loc[:, feature_names]

    values = data.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("SHAP input contains NaN or infinite values.")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(
        data,
        check_additivity=False
    )

    # Handle SHAP versions that return a list for multiple classes.
    if isinstance(shap_values, list):
        if class_index >= len(shap_values):
            raise ValueError("Requested SHAP class index is unavailable.")
        shap_values = shap_values[class_index]

    shap_values = np.asarray(shap_values)

    # Handle output shaped as:
    # (samples, features, classes)
    if shap_values.ndim == 3:
        if shap_values.shape[1] == len(feature_names):
            if class_index >= shap_values.shape[2]:
                raise ValueError("Requested SHAP class index is unavailable.")
            shap_values = shap_values[:, :, class_index]

        # Alternative layout: (classes, samples, features)
        elif shap_values.shape[2] == len(feature_names):
            if class_index >= shap_values.shape[0]:
                raise ValueError("Requested SHAP class index is unavailable.")
            shap_values = shap_values[class_index]

    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    expected_shape = (len(data), len(feature_names))

    if shap_values.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP calculation returned non-finite values.")

    return shap_values


def explain_prediction(
    model,
    row,
    feature_names=None,
    class_index=1
):
    """
    Calculate local SHAP contributions for one traffic record.

    Returns columns:
    Feature, Feature Value, SHAP Value, Absolute Impact.
    """

    if isinstance(row, pd.Series):
        row = row.to_frame().T

    if not isinstance(row, pd.DataFrame):
        row = pd.DataFrame(row)

    if len(row) != 1:
        raise ValueError("Local SHAP requires exactly one traffic record.")

    if feature_names is None:
        feature_names = list(row.columns)

    row = row.loc[:, feature_names]

    shap_values = _calculate_shap_matrix(
        model,
        row,
        feature_names,
        class_index
    )

    result = pd.DataFrame({
        "Feature": feature_names,
        "Feature Value": row.iloc[0].to_numpy(),
        "SHAP Value": shap_values[0],
    })

    result["Absolute Impact"] = result["SHAP Value"].abs()

    return result.sort_values(
        "Absolute Impact",
        ascending=False
    ).reset_index(drop=True)


def get_global_feature_importance(
    model,
    X,
    feature_names=None,
    max_samples=500
):
    """
    Calculate global importance using mean absolute SHAP values.

    Returns columns:
    Feature, SHAP Importance.
    """

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=feature_names)

    if feature_names is None:
        feature_names = list(X.columns)

    X = X.loc[:, feature_names].copy()

    if X.empty:
        raise ValueError("No records supplied for global SHAP analysis.")

    if max_samples is not None and len(X) > max_samples:
        X = X.sample(
            n=max_samples,
            random_state=42
        )

    shap_values = _calculate_shap_matrix(
        model,
        X,
        feature_names,
        class_index=1
    )

    importance = np.abs(shap_values).mean(axis=0)

    result = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Importance": importance
    })

    return result.sort_values(
        "SHAP Importance",
        ascending=False
    ).reset_index(drop=True)
