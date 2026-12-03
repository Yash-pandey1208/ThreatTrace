
from pydantic import BaseModel, ConfigDict


class PredictionRequest(BaseModel):
    """
    Represents one network-flow record containing
    the 65 features required by the XGBoost models.
    """

    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]
