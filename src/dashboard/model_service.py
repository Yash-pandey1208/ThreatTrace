
"""API-based inference helpers for the ThreatTrace dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MULTICLASS_DIR = PROJECT_ROOT / "models" / "xgboost"
BINARY_DIR = PROJECT_ROOT / "models" / "XGBoost_Binary"


def get_secret(name: str) -> str | None:
    """Read a setting from environment variables or Streamlit Secrets."""

    value = os.getenv(name)

    if value:
        return value.strip()

    try:
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:
        value = None

    return str(value).strip() if value else None


def get_api_base_url() -> str:
    """Get the API URL from environment variables or Streamlit Secrets."""

    api_url = get_secret("THREATTRACE_API_URL")

    if not api_url:
        api_url = "http://127.0.0.1:8000"

    return api_url.rstrip("/")


API_BASE_URL = get_api_base_url()
PREDICT_URL = f"{API_BASE_URL}/predict"
API_KEY = get_secret("THREATTRACE_API_KEY")


class ModelLoadError(RuntimeError):
    """Raised when a trained model or its metadata cannot be loaded."""


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise ModelLoadError(f"Required model file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_model_bundle(model_dir: Path) -> dict[str, Any]:
    """Load local model information needed by the dashboard and SHAP."""

    model_path = model_dir / (
        "xgboost_multiclass.json"
        if model_dir.name.lower() == "xgboost"
        else "xgboost_binary.json"
    )

    feature_columns = _read_json(
        model_dir / "feature_columns.json"
    )

    metadata = _read_json(
        model_dir / "metadata.json"
    )

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ModelLoadError("Invalid feature list.")

    if not model_path.exists():
        raise ModelLoadError(f"Trained model not found: {model_path}")

    booster = xgb.Booster()

    try:
        booster.load_model(str(model_path))
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load {model_path.name}: {exc}"
        ) from exc

    return {
        "booster": booster,
        "features": feature_columns,
        "metadata": metadata,
        "model_path": model_path,
    }


def load_models() -> dict[str, Any]:
    """Load local model information for SHAP and model information."""

    return {
        "binary": load_model_bundle(BINARY_DIR),
        "multiclass": load_model_bundle(MULTICLASS_DIR),
    }


def prepare_input(
    data: pd.DataFrame,
    feature_columns: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Validate input and arrange features in training order."""

    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("The uploaded dataset is empty.")

    missing = [
        column for column in feature_columns
        if column not in data.columns
    ]

    if missing:
        preview = ", ".join(missing[:8])
        suffix = " ..." if len(missing) > 8 else ""

        raise ValueError(
            f"CSV is missing {len(missing)} required model "
            f"feature(s): {preview}{suffix}."
        )

    matrix = data.loc[:, feature_columns].copy()

    for column in feature_columns:
        matrix[column] = pd.to_numeric(
            matrix[column],
            errors="coerce"
        )

    values = matrix.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Feature values cannot contain missing, non-numeric, "
            "NaN, or infinite values."
        )

    return matrix.astype(float), []


def decode_multiclass_labels(
    class_ids: np.ndarray,
    project_root: Path = PROJECT_ROOT
) -> list[str]:
    """Decode class IDs using the saved LabelEncoder."""

    encoder_path = (
        project_root
        / "models"
        / "xgboost"
        / "label_encoder.joblib"
    )

    if not encoder_path.exists():
        raise ModelLoadError(
            f"Label encoder not found: {encoder_path}"
        )

    try:
        encoder = joblib.load(encoder_path)

        labels = encoder.inverse_transform(
            class_ids.astype(int)
        )

        return [str(value) for value in labels]

    except Exception as exc:
        raise ValueError(
            f"Could not decode multiclass predictions: {exc}"
        ) from exc


def analyze_dataframe(
    data: pd.DataFrame,
    models: dict[str, Any]
) -> tuple[pd.DataFrame, list[str]]:
    """Send CSV data to FastAPI and construct dashboard results."""

    features = models["binary"]["features"]

    matrix, warnings = prepare_input(
        data,
        features
    )

    csv_bytes = data.to_csv(index=False).encode("utf-8")

    if not API_KEY:
        raise RuntimeError(
            "THREATTRACE_API_KEY is not configured. "
            "Set it in the backend environment and dashboard Secrets."
        )

    try:
        response = requests.post(
            PREDICT_URL,
            files={
                "file": (
                    "traffic.csv",
                    csv_bytes,
                    "text/csv"
                )
            },
            headers={
                "X-API-Key": API_KEY
            },
            timeout=180
        )

        response.raise_for_status()
        payload = response.json()

    except requests.exceptions.HTTPError as exc:
        try:
            detail = response.json().get(
                "detail",
                response.text
            )
        except ValueError:
            detail = response.text

        raise ValueError(
            f"FastAPI prediction failed: {detail}"
        ) from exc

    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Cannot connect to ThreatTrace API at {API_BASE_URL}. "
            "Check that the FastAPI server and tunnel are running."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            "The API request timed out while analyzing the CSV."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"API request failed: {exc}"
        ) from exc

    except ValueError as exc:
        raise ValueError(
            f"Invalid API response: {exc}"
        ) from exc

    try:
        binary_scores = np.asarray(
            payload["binary_predictions"],
            dtype=float
        )

        multiclass_ids = np.asarray(
            payload["multiclass_predictions"],
            dtype=int
        ).reshape(-1)

        multiclass_scores = np.asarray(
            payload["multiclass_probabilities"],
            dtype=float
        )

        total_records = int(payload["total_records"])

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"API returned an invalid prediction structure: {exc}"
        ) from exc

    expected_records = len(data)

    if total_records != expected_records:
        raise ValueError("API record count does not match uploaded CSV.")

    if binary_scores.shape != (expected_records, 2):
        raise ValueError(
            f"Unexpected binary prediction shape: {binary_scores.shape}"
        )

    if multiclass_ids.shape != (expected_records,):
        raise ValueError(
            "Unexpected multiclass prediction count."
        )

    if (
        multiclass_scores.ndim != 2
        or multiclass_scores.shape[0] != expected_records
    ):
        raise ValueError(
            f"Unexpected multiclass probability shape: "
            f"{multiclass_scores.shape}"
        )

    if not (
        np.isfinite(binary_scores).all()
        and np.isfinite(multiclass_scores).all()
    ):
        raise ValueError("API returned non-finite probabilities.")

    multiclass_labels = decode_multiclass_labels(
        multiclass_ids
    )

    threshold = float(
        models["binary"]["metadata"].get("threshold", 0.5)
    )

    binary_ids = (
        binary_scores[:, 1] >= threshold
    ).astype(int)

    result = data.copy()

    result["Threat Status"] = np.where(
        binary_ids == 1,
        "ATTACK",
        "Normal"
    )

    result["Attack Type"] = [
        ("Normal" if str(label).strip().upper() == "BENIGN" else label)
        if binary_ids[i] == 1
        else "Normal"
        for i, label in enumerate(multiclass_labels)
    ]

    result["Attack Probability"] = binary_scores[:, 1]

    result["Normal Traffic"] = np.max(
        multiclass_scores,
        axis=1
    )

    result["Predicted Class ID"] = multiclass_ids

    return result, warnings
