
from functools import lru_cache
from pathlib import Path
import json
import joblib
import xgboost as xgb


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Model directories
MULTICLASS_DIR = PROJECT_ROOT / "models" / "xgboost"
BINARY_DIR = PROJECT_ROOT / "models" / "XGBoost_Binary"

@lru_cache(maxsize=1)
def load_models():
    """
    Load both trained XGBoost models, feature mappings
    and the multiclass label encoder.
    """

    # Model artifact paths
    multiclass_path = MULTICLASS_DIR / "xgboost_multiclass.json"
    binary_path = BINARY_DIR / "xgboost_binary.json"

    multiclass_features_path = MULTICLASS_DIR / "feature_columns.json"
    binary_features_path = BINARY_DIR / "feature_columns.json"

    encoder_path = MULTICLASS_DIR / "label_encoder.joblib"

    # Verify that all required files exist
    required_files = [
        multiclass_path,
        binary_path,
        multiclass_features_path,
        binary_features_path,
        encoder_path
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required model artifact not found: {file_path}"
            )

    # Load feature mappings
    with open(multiclass_features_path, "r") as file:
        multiclass_features = json.load(file)

    with open(binary_features_path, "r") as file:
        binary_features = json.load(file)

    # Validate feature mappings
    if not isinstance(multiclass_features, list):
        raise ValueError("Multiclass feature mapping must be a list.")

    if not isinstance(binary_features, list):
        raise ValueError("Binary feature mapping must be a list.")

    if len(multiclass_features) != 65:
        raise ValueError("Expected exactly 65 multiclass features.")

    if len(binary_features) != 65:
        raise ValueError("Expected exactly 65 binary features.")

    if len(set(multiclass_features)) != 65:
        raise ValueError("Duplicate features in multiclass mapping.")

    if len(set(binary_features)) != 65:
        raise ValueError("Duplicate features in binary mapping.")

    if multiclass_features != binary_features:
        raise ValueError("Binary and multiclass feature orders differ.")

    # Load binary XGBoost model
    binary_model = xgb.XGBClassifier()
    binary_model.load_model(str(binary_path))

    # Load multiclass XGBoost model
    multiclass_model = xgb.XGBClassifier()
    multiclass_model.load_model(str(multiclass_path))

    # Verify model input dimensions
    if binary_model.n_features_in_ != len(binary_features):
        raise ValueError("Binary model feature count mismatch.")

    if multiclass_model.n_features_in_ != len(multiclass_features):
        raise ValueError("Multiclass model feature count mismatch.")

    # Load multiclass label encoder
    label_encoder = joblib.load(encoder_path)

    if not hasattr(label_encoder, "classes_"):
        raise ValueError("Invalid multiclass label encoder.")

    if len(label_encoder.classes_) != 15:
        raise ValueError("Expected exactly 15 multiclass labels.")

    print("ThreatTrace models loaded successfully.")
    print("Binary model: 65 features")
    print("Multiclass model: 65 features")
    print("Multiclass classes:", list(label_encoder.classes_))

    return {
        "binary_model": binary_model,
        "multiclass_model": multiclass_model,
        "feature_columns": multiclass_features,
        "label_encoder": label_encoder
    }
