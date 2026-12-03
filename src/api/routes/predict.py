
import io

import numpy as np
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Check uploaded file type
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    # Read uploaded CSV
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded CSV file."
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV contains no records."
        )

    # Load required feature mapping
    from src.api.utils.model_loader import load_models

    try:
        models = load_models()
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {str(error)}"
        )

    feature_columns = models["feature_columns"]

    # Check for missing features
    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "CSV is missing required features.",
                "missing_features": missing_features
            }
        )

    # Extract features in the exact training order
    try:
        X = df[feature_columns].apply(
            pd.to_numeric, errors="raise"
        )

        X = X.to_numpy(dtype=np.float32)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="All 65 features must contain numeric values."
        )

    # Reject NaN and infinite values
    if not np.isfinite(X).all():
        raise HTTPException(
            status_code=400,
            detail="Feature values cannot contain NaN or infinity."
        )

    # Run both models
    try:
        binary_model = models["binary_model"]
        multiclass_model = models["multiclass_model"]

        binary_probabilities = binary_model.predict_proba(X)
        multiclass_predictions = multiclass_model.predict(X)
        multiclass_probabilities = multiclass_model.predict_proba(X)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    # Convert model outputs into API-friendly values
    return {
        "message": "Prediction completed successfully.",
        "total_records": len(df),
        "binary_predictions": binary_probabilities.tolist(),
        "multiclass_predictions": multiclass_predictions.tolist(),
        "multiclass_probabilities": multiclass_probabilities.tolist()
    }
