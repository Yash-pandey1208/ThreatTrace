
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)

TEST_API_KEY = "threattrace-test-api-key"
AUTH_HEADERS = {"X-API-Key": TEST_API_KEY}

DATASET_PATH = (
    Path(__file__).parent
    / "data"
    / "test_network_traffic.csv"
)


@pytest.fixture(autouse=True)
def configure_test_api_key(monkeypatch):
    monkeypatch.setenv("THREATTRACE_API_KEY", TEST_API_KEY)


@pytest.fixture
def test_csv():
    return DATASET_PATH.read_bytes()


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_real_dataset_prediction(test_csv):
    response = client.post(
        "/predict",
        files={
            "file": (
                "test_network_traffic.csv",
                test_csv,
                "text/csv",
            )
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_records"] == 30
    assert len(result["binary_predictions"]) == 30
    assert len(result["multiclass_predictions"]) == 30
    assert len(result["multiclass_probabilities"]) == 30

    assert all(len(row) == 2 for row in result["binary_predictions"])
    assert all(
        len(row) == 15
        for row in result["multiclass_probabilities"]
    )


def test_reject_non_csv_file():
    response = client.post(
        "/predict",
        files={
            "file": (
                "traffic.txt",
                b"invalid file",
                "text/plain",
            )
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only CSV files are supported."


def test_reject_missing_features(test_csv):
    df = pd.read_csv(io.BytesIO(test_csv))
    df = df.drop(columns=[df.columns[0]])

    csv_bytes = df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/predict",
        files={
            "file": (
                "missing_features.csv",
                csv_bytes,
                "text/csv",
            )
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 400
    assert response.json()["detail"]["message"] == (
        "CSV is missing required features."
    )


def test_reject_non_numeric_feature(test_csv):
    df = pd.read_csv(io.BytesIO(test_csv))

    first_column = df.columns[0]
    df[first_column] = df[first_column].astype(object)
    df.loc[0, first_column] = "invalid_value"

    csv_bytes = df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid_values.csv",
                csv_bytes,
                "text/csv",
            )
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "All 65 features must contain numeric values."
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "All 65 features must contain numeric values."
    )


    csv_bytes = df.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid_values.csv",
                csv_bytes,
                "text/csv",
            )
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "All 65 features must contain numeric values."
    )


def test_predict_requires_valid_api_key():
    missing_header_response = client.post(
        "/predict",
        files={"file": ("traffic.csv", b"col\n1\n", "text/csv")},
    )
    assert missing_header_response.status_code == 401
    assert missing_header_response.json()["detail"] == "Invalid or missing API key."

    wrong_header_response = client.post(
        "/predict",
        files={"file": ("traffic.csv", b"col\n1\n", "text/csv")},
        headers={"X-API-Key": "wrong-key"},
    )
    assert wrong_header_response.status_code == 401
    assert wrong_header_response.json()["detail"] == "Invalid or missing API key."


def test_predict_returns_503_when_api_key_not_configured(monkeypatch):
    monkeypatch.delenv("THREATTRACE_API_KEY", raising=False)
    response = client.post(
        "/predict",
        files={"file": ("traffic.csv", b"col\n1\n", "text/csv")},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Prediction API authentication is not configured."
    )
