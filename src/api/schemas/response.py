
from pydantic import BaseModel, Field


class PredictionResult(BaseModel):
    """Prediction result for one network-flow record."""

    record_id: str
    threat_status: str
    attack_type: str
    attack_probability: float = Field(ge=0.0, le=1.0)
    classification_confidence: float = Field(ge=0.0, le=1.0)
    predicted_class_id: int


class PredictionResponse(BaseModel):
    """Response containing predictions for uploaded records."""

    total_records: int
    results: list[PredictionResult]
