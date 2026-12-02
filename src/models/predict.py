
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=2)
def load_model_artifacts(model_type="multiclass"):
    """
    Load an existing trained XGBoost model and its supporting files.
    Models are loaded once and reused.
    """

    model_type = model_type.lower()

    if model_type == "binary":
        model_dir = PROJECT_ROOT / "models" / "XGBoost_Binary"
        model_file = model_dir / "xgboost_binary.json"
        feature_file = model_dir / "feature_columns.json"
        encoder_file = None

    elif model_type == "multiclass":
        model_dir = PROJECT_ROOT / "models" / "xgboost"
        model_file = model_dir / "xgboost_multiclass.json"
        feature_file = model_dir / "feature_columns.json"
        encoder_file = model_dir / "label_encoder.joblib"

    else:
        raise ValueError(
            "model_type must be 'binary' or 'multiclass'."
        )

    metadata_file = model_dir / "metadata.json"

    # Check required files
    required_files = [model_file, feature_file]

    if encoder_file is not None:
        required_files.append(encoder_file)

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    # Load feature names
    with open(feature_file, "r", encoding="utf-8") as file:
        feature_data = json.load(file)

    if isinstance(feature_data, list):
        feature_columns = feature_data
    else:
        feature_columns = (
            feature_data.get("feature_columns")
            or feature_data.get("features")
            or feature_data.get("columns")
        )

    if not feature_columns:
        raise ValueError(
            f"No feature columns found in {feature_file}"
        )

    # Load trained XGBoost model
    model = xgb.Booster()
    model.load_model(str(model_file))

    # Load label encoder for multiclass predictions
    label_encoder = None

    if encoder_file is not None:
        label_encoder = joblib.load(encoder_file)

    # Read model metadata if available
    metadata = {}

    if metadata_file.exists():
        with open(metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

    threshold = float(metadata.get("threshold", 0.5))

    return {
        "model": model,
        "feature_columns": feature_columns,
        "label_encoder": label_encoder,
        "threshold": threshold,
        "metadata": metadata
    }


def prepare_input(input_data, feature_columns):
    """
    Validate and arrange input data in the exact feature order
    expected by the trained model.
    """

    if isinstance(input_data, pd.Series):
        input_data = input_data.to_frame().T

    if not isinstance(input_data, pd.DataFrame):
        input_data = pd.DataFrame(input_data)

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    missing_columns = [
        col for col in feature_columns
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Keep only model features and preserve training order
    prepared_data = input_data[feature_columns].copy()

    # Convert feature values to numeric
    for column in feature_columns:
        prepared_data[column] = pd.to_numeric(
            prepared_data[column],
            errors="raise"
        )

    # XGBoost accepts NaN but not infinity
    prepared_data = prepared_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return prepared_data


def predict_binary(input_data):
    """
    Predict whether network traffic is BENIGN or ATTACK.
    """

    artifacts = load_model_artifacts("binary")

    prepared_data = prepare_input(
        input_data,
        artifacts["feature_columns"]
    )

    dmatrix = xgb.DMatrix(
        prepared_data,
        feature_names=artifacts["feature_columns"]
    )

    probabilities = artifacts["model"].predict(dmatrix)

    results = []

    for probability in probabilities:
        attack_probability = float(probability)

        is_attack = (
            attack_probability >= artifacts["threshold"]
        )

        prediction = "ATTACK" if is_attack else "BENIGN"

        confidence = (
            attack_probability
            if is_attack
            else 1 - attack_probability
        )

        results.append({
            "prediction": prediction,
            "confidence": confidence,
            "attack_probability": attack_probability
        })

    return results


def predict_multiclass(input_data):
    """
    Identify the specific type of network traffic or attack.
    """

    artifacts = load_model_artifacts("multiclass")

    prepared_data = prepare_input(
        input_data,
        artifacts["feature_columns"]
    )

    dmatrix = xgb.DMatrix(
        prepared_data,
        feature_names=artifacts["feature_columns"]
    )

    probabilities = artifacts["model"].predict(dmatrix)

    # Handle a single prediction if the output is one-dimensional
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(1, -1)

    results = []

    for probability_row in probabilities:
        predicted_class_id = int(np.argmax(probability_row))

        predicted_label = artifacts["label_encoder"].inverse_transform(
            [predicted_class_id]
        )[0]

        confidence = float(
            probability_row[predicted_class_id]
        )

        class_probabilities = {
            str(label): float(probability)
            for label, probability in zip(
                artifacts["label_encoder"].classes_,
                probability_row
            )
        }

        results.append({
            "prediction": str(predicted_label),
            "class_id": predicted_class_id,
            "confidence": confidence,
            "class_probabilities": class_probabilities
        })

    return results


def predict_traffic(input_data, model_type="multiclass"):
    """
    Main prediction function.

    model_type:
        'binary'     -> BENIGN or ATTACK
        'multiclass' -> Specific attack category
    """

    if model_type == "binary":
        return predict_binary(input_data)

    elif model_type == "multiclass":
        return predict_multiclass(input_data)

    else:
        raise ValueError(
            "Choose either 'binary' or 'multiclass'."
        )


def get_model(model_type="multiclass"):
    """
    Return the trained XGBoost model.
    Useful for SHAP explainability.
    """

    return load_model_artifacts(model_type)["model"]
