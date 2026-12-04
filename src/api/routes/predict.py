
import itertools
import os
import secrets

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Header,
    Depends,
)

router = APIRouter()

BATCH_SIZE = 32


def verify_api_key(x_api_key: str | None = Header(default=None)):
    """Authenticate prediction requests using an API key."""

    expected_key = os.getenv("THREATTRACE_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Prediction API authentication is not configured."
        )

    if not x_api_key or not secrets.compare_digest(
        x_api_key, expected_key
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )


@router.post("/predict", dependencies=[Depends(verify_api_key)])
async def predict(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    from src.api.utils.model_loader import load_models

    try:
        models = load_models()
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {str(error)}"
        )

    feature_columns = models["feature_columns"]
    binary_model = models["binary_model"]
    multiclass_model = models["multiclass_model"]

    binary_predictions = []
    multiclass_predictions = []
    multiclass_probabilities = []
    total_records = 0

    try:
        await file.seek(0)

        csv_reader = pd.read_csv(
            file.file,
            chunksize=BATCH_SIZE
        )

        first_chunk = next(csv_reader)

    except StopIteration:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV contains no records."
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded CSV file."
        )

    missing_features = [
        column for column in feature_columns
        if column not in first_chunk.columns
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "CSV is missing required features.",
                "missing_features": missing_features
            }
        )

    try:
        for chunk in itertools.chain([first_chunk], csv_reader):

            if chunk.empty:
                continue

            try:
                X = chunk[feature_columns].apply(
                    pd.to_numeric,
                    errors="raise"
                ).to_numpy(dtype=np.float32)

            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail="All 65 features must contain numeric values."
                )

            if not np.isfinite(X).all():
                raise HTTPException(
                    status_code=400,
                    detail="Feature values cannot contain NaN or infinity."
                )

            try:
                binary_probs = binary_model.predict_proba(X)
                multiclass_probs = multiclass_model.predict_proba(X)

                predicted_indices = np.argmax(
                    multiclass_probs,
                    axis=1
                )

                multiclass_classes = np.asarray(
                    multiclass_model.classes_
                )

                predicted_classes = multiclass_classes[
                    predicted_indices
                ]

            except Exception as error:
                raise HTTPException(
                    status_code=500,
                    detail=f"Prediction failed: {str(error)}"
                )

            binary_predictions.extend(binary_probs.tolist())
            multiclass_predictions.extend(
                predicted_classes.tolist()
            )
            multiclass_probabilities.extend(
                multiclass_probs.tolist()
            )

            total_records += len(chunk)

            del X
            del binary_probs
            del multiclass_probs
            del predicted_indices
            del predicted_classes

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process the uploaded CSV file."
        )

    if total_records == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV contains no records."
        )

    return {
        "message": "Prediction completed successfully.",
        "total_records": total_records,
        "binary_predictions": binary_predictions,
        "multiclass_predictions": multiclass_predictions,
        "multiclass_probabilities": multiclass_probabilities
    }
