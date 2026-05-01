from typing import Dict
from pydantic import BaseModel


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    confidence: float
    description: str
    probabilities: Dict[str, float]
