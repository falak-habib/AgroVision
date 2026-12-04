"""
Crop disease prediction routes for AgroVision API.
Integrates the validated PyTorch MobileNetV2 predictor with JWT authentication
and pre-inference image quality validation.
"""

import logging
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.app.api.deps import get_current_user, get_leaf_detector, get_predictor
from backend.app.core.config import Settings, get_settings
from backend.app.models.user import User
from backend.app.schemas.prediction import PredictionResponse
from backend.app.services.prediction_service import (
    EmptyUploadError,
    InvalidImageUploadError,
    NoLeafDetectedError,
    PredictionServiceError,
    UploadTooLargeError,
    read_upload_file_limited,
    run_crop_disease_prediction,
)
from backend.leaf_presence.detector import LeafPresenceDetector
from backend.ml.predictor import CropDiseasePredictor

logger = logging.getLogger("agrovision.routes.predictions")

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"description": "Empty upload"},
        401: {"description": "Missing, invalid, or expired authentication token"},
        403: {"description": "Inactive user account"},
        413: {"description": "Uploaded file exceeds maximum allowed size"},
        415: {"description": "Unsupported image format"},
        422: {"description": "Image validation failed or no identifiable leaf detected (NO_LEAF_DETECTED)"},
        500: {"description": "Internal prediction error"},
        503: {"description": "Prediction model unavailable"},
    },
    summary="Screen Crop Leaf Image for Disease",
    description=(
        "Upload a crop leaf photograph (JPEG, PNG, WEBP, BMP) for AI disease screening. "
        "Requires Bearer JWT authentication. Returns calibrated prediction or ABSTAIN if uncertain."
    ),
)
async def predict_crop_disease(
    file: UploadFile = File(..., description="Crop leaf image file (JPEG, PNG, WEBP, BMP)"),
    current_user: User = Depends(get_current_user),
    predictor: CropDiseasePredictor = Depends(get_predictor),
    leaf_detector: LeafPresenceDetector = Depends(get_leaf_detector),
    settings: Settings = Depends(get_settings),
) -> PredictionResponse:
    """
    Authenticate user, read and validate uploaded leaf image, and execute ML screening.
    Does not persist images or prediction history in this phase.
    """
    try:
        image_bytes = await read_upload_file_limited(
            file=file,
            max_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )
    except EmptyUploadError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"reason": "EMPTY_UPLOAD", "message": str(exc)},
        ) from exc
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={"reason": "FILE_TOO_LARGE", "message": str(exc)},
        ) from exc

    try:
        result = run_crop_disease_prediction(
            predictor=predictor,
            image_bytes=image_bytes,
            leaf_detector=leaf_detector,
        )
    except NoLeafDetectedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"reason": exc.reason, "message": exc.message},
        ) from exc
    except InvalidImageUploadError as exc:
        if exc.reason == "UNSUPPORTED_IMAGE_FORMAT":
            status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        elif exc.reason == "FILE_TOO_LARGE":
            status_code = status.HTTP_413_CONTENT_TOO_LARGE
        else:
            status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

        raise HTTPException(
            status_code=status_code,
            detail={"reason": exc.reason, "message": exc.message},
        ) from exc
    except PredictionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"reason": "PREDICTION_FAILED", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error in prediction endpoint for user_id=%s: %s", current_user.id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"reason": "INTERNAL_ERROR", "message": "An unexpected error occurred during prediction."},
        ) from exc

    return PredictionResponse(**result)
