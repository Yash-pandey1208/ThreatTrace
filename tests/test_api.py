
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)

DATASET_PATH = (
    Path(__file__).parent
    / "data"
    / "test_network_traffic.csv"
)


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
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "All 65 features must contain numeric values."
    )
