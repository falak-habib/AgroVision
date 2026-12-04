"""
Pydantic v2 schemas for crop disease prediction requests and responses.
Reflects the exact output contract of backend.ml.predictor.CropDiseasePredictor.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PredictionCandidate(BaseModel):
    """Individual candidate class prediction from calibrated softmax probabilities."""

    class_index: int = Field(..., ge=0, le=37, description="Model output class index (0-37)")
    canonical_class: str = Field(..., description="Canonical class label (Crop__Disease)")
    crop: str = Field(..., description="Parsed botanical crop name")
    disease: str = Field(..., description="Parsed disease or 'Healthy' condition")
    is_healthy: bool = Field(..., description="True if the class represents a healthy leaf")
    display_name: str = Field(..., description="Human-readable label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Temperature-calibrated probability")


class PredictionResponse(BaseModel):
    """Structured response for POST /api/v1/predictions/predict."""

    status: Literal["PREDICTION_AVAILABLE", "ABSTAIN"] = Field(
        ...,
        description="PREDICTION_AVAILABLE if confidence >= abstain_threshold; ABSTAIN if uncertain.",
    )
    is_abstained: bool = Field(
        ...,
        description="True when confidence is below abstain_threshold and prediction is flagged as uncertain.",
    )
    message: str = Field(..., description="Diagnostic status or referral guidance message")
    crop: str = Field(..., description="Top predicted crop species")
    disease: str = Field(..., description="Top predicted disease or 'Healthy'")
    is_healthy: bool = Field(..., description="Whether the top prediction is a healthy leaf")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Temperature-calibrated softmax confidence score (not a guaranteed real-world probability)",
    )
    class_index: int = Field(..., ge=0, le=37, description="Top predicted class index")
    canonical_class: str = Field(..., description="Canonical class identifier")
    display_name: str = Field(..., description="Formatted crop and disease display label")
    top_candidates: List[PredictionCandidate] = Field(
        ...,
        description="Top-K ranked candidate predictions",
    )
    abstain_threshold: float = Field(
        ...,
        description="Configured confidence threshold below which predictions abstain",
    )
    temperature_applied: float = Field(
        ...,
        description="Temperature scaling factor T applied to logits before softmax",
    )
    validation_details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Pre-inference image quality metrics (dimensions, luminance, sharpness)",
    )
