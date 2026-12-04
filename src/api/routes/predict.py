
import itertools

import numpy as np
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

BATCH_SIZE = 32


@router.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    # Load models once (cached by model_loader)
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

    # Initialize result collections
    binary_predictions = []
    multiclass_predictions = []
    multiclass_probabilities = []
    total_records = 0

    # Read CSV incrementally instead of loading the entire file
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

    # Validate required columns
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

    # Process one batch at a time
    try:
        for chunk in itertools.chain([first_chunk], csv_reader):

            if chunk.empty:
                continue

            # Convert only the current batch to float32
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

            # Reject NaN and infinity
            if not np.isfinite(X).all():
                raise HTTPException(
                    status_code=400,
                    detail="Feature values cannot contain NaN or infinity."
                )

            # Binary prediction
            try:
                binary_probs = binary_model.predict_proba(X)

                # Multiclass prediction
                multiclass_probs = multiclass_model.predict_proba(X)

                # Derive predicted class from probabilities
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

            # Store this batch's results
            binary_predictions.extend(binary_probs.tolist())

            multiclass_predictions.extend(
                predicted_classes.tolist()
            )

            multiclass_probabilities.extend(
                multiclass_probs.tolist()
            )

            total_records += len(chunk)

            # Release temporary batch arrays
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
