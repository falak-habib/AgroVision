"""
Prediction service managing thread-safe singleton model lifecycle,
bounded upload reading, and inference orchestration via backend.ml.
"""

import logging
import threading
from typing import Any, Dict, Optional
from fastapi import UploadFile

from backend.app.core.config import get_settings
from backend.leaf_presence.detector import (
    LeafPresenceArtifactError,
    LeafPresenceDetector,
    LeafPresenceInferenceError,
)
from backend.ml.exceptions import InferenceError, ModelArtifactError
from backend.ml.image_validator import ImageValidator
from backend.ml.predictor import CropDiseasePredictor

logger = logging.getLogger("agrovision.prediction")

_predictor_instance: Optional[CropDiseasePredictor] = None
_predictor_lock = threading.Lock()

_leaf_detector_instance: Optional[LeafPresenceDetector] = None
_leaf_detector_lock = threading.Lock()


class PredictionServiceError(Exception):
    """Base exception for prediction service layer."""
    pass


class EmptyUploadError(PredictionServiceError):
    """Raised when an uploaded file has zero bytes."""
    pass


class UploadTooLargeError(PredictionServiceError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_SIZE_BYTES."""
    pass


class InvalidImageUploadError(PredictionServiceError):
    """Raised when ImageValidator rejects the uploaded image."""
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


class ModelUnavailableError(PredictionServiceError):
    """Raised when the ML model fails to initialize."""
    pass


class NoLeafDetectedError(PredictionServiceError):
    """Raised when the binary leaf-presence gatekeeper detects no identifiable leaf."""
    def __init__(
        self,
        message: str = (
            "No identifiable plant leaf was detected in the uploaded image. "
            "Please upload a clear photograph showing at least one leaf."
        ),
    ):
        super().__init__(message)
        self.reason = "NO_LEAF_DETECTED"
        self.message = message


def get_crop_disease_predictor() -> CropDiseasePredictor:
    """
    Thread-safe lazy singleton returning the initialized CropDiseasePredictor.
    Ensures the MobileNetV2 model is loaded exactly once per process.
    """
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                settings = get_settings()
                try:
                    validator = ImageValidator(max_file_size=settings.MAX_UPLOAD_SIZE_BYTES)
                    _predictor_instance = CropDiseasePredictor(validator=validator)
                    logger.info("CropDiseasePredictor initialized successfully on CPU.")
                except ModelArtifactError as exc:
                    logger.error("Failed to initialize CropDiseasePredictor: %s", type(exc).__name__)
                    raise ModelUnavailableError("Prediction model is currently unavailable.") from exc
                except Exception as exc:
                    logger.error("Unexpected error initializing predictor: %s", type(exc).__name__)
                    raise ModelUnavailableError("Prediction model is currently unavailable.") from exc
    return _predictor_instance


async def read_upload_file_limited(
    file: UploadFile,
    max_bytes: int,
    chunk_size: int = 65536,
) -> bytes:
    """
    Read an uploaded file in bounded chunks to prevent memory exhaustion on oversized uploads.
    Always closes the UploadFile handle.
    """
    chunks = []
    total_bytes = 0
    try:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise UploadTooLargeError(
                    f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
                )
            chunks.append(chunk)
    finally:
        await file.close()

    if total_bytes == 0:
        raise EmptyUploadError("Uploaded file is empty.")

    return b"".join(chunks)


def get_leaf_presence_detector() -> LeafPresenceDetector:
    """
    Thread-safe lazy singleton returning the initialized LeafPresenceDetector.
    Ensures the MobileNetV3-Small gatekeeper model is loaded exactly once per process.
    """
    global _leaf_detector_instance
    if _leaf_detector_instance is None:
        with _leaf_detector_lock:
            if _leaf_detector_instance is None:
                try:
                    _leaf_detector_instance = LeafPresenceDetector()
                    logger.info("LeafPresenceDetector initialized successfully on CPU.")
                except LeafPresenceArtifactError as exc:
                    logger.error("Failed to initialize LeafPresenceDetector: %s", type(exc).__name__)
                    raise ModelUnavailableError("Leaf-presence model is currently unavailable.") from exc
                except Exception as exc:
                    logger.error("Unexpected error initializing leaf detector: %s", type(exc).__name__)
                    raise ModelUnavailableError("Leaf-presence model is currently unavailable.") from exc
    return _leaf_detector_instance


def run_crop_disease_prediction(
    predictor: CropDiseasePredictor,
    image_bytes: bytes,
    leaf_detector: Optional[LeafPresenceDetector] = None,
) -> Dict[str, Any]:
    """
    Execute image validation, binary leaf-presence gating, and disease prediction.
    Avoids duplicate image decoding by passing the validated RGB PIL Image forward.
    Maps INVALID_IMAGE to InvalidImageUploadError and NO_LEAF_PRESENT to NoLeafDetectedError.
    """
    detector = leaf_detector if leaf_detector is not None else get_leaf_presence_detector()
    validator = (
        predictor.validator
        if isinstance(getattr(predictor, "validator", None), ImageValidator)
        else ImageValidator(max_file_size=get_settings().MAX_UPLOAD_SIZE_BYTES)
    )

    val_res, verified_img = validator.validate(image_bytes)
    if not val_res.is_valid or verified_img is None:
        raise InvalidImageUploadError(
            reason=val_res.reason or "INVALID_IMAGE",
            message=val_res.message or "Invalid image upload.",
        )

    try:
        leaf_res = detector.predict(verified_img)
    except LeafPresenceInferenceError as exc:
        logger.error("Leaf-presence inference failed: %s", type(exc).__name__)
        raise PredictionServiceError("Failed to process image for leaf detection.") from exc

    if not leaf_res.get("is_leaf_present"):
        raise NoLeafDetectedError()

    try:
        result = predictor.predict(verified_img, validate=True, top_k=3)
    except InferenceError as exc:
        logger.error("ML inference failed: %s", type(exc).__name__)
        raise PredictionServiceError("Failed to process image for disease prediction.") from exc

    if result.get("status") == "INVALID_IMAGE":
        raise InvalidImageUploadError(
            reason=result.get("reason") or "INVALID_IMAGE",
            message=result.get("message") or "Invalid image upload.",
        )

    result["is_abstained"] = result.get("status") == "ABSTAIN"
    return result
