"""AgroVision Services Package."""

from backend.app.services.auth_service import (
    AuthServiceError,
    EmailAlreadyExistsError,
    InactiveAccountError,
    InvalidCredentialsError,
    authenticate_user,
    create_user,
    get_user_by_email,
    get_user_by_id,
    issue_access_token,
    normalize_email,
)
from backend.app.services.prediction_service import (
    EmptyUploadError,
    InvalidImageUploadError,
    ModelUnavailableError,
    PredictionServiceError,
    UploadTooLargeError,
    get_crop_disease_predictor,
    read_upload_file_limited,
    run_crop_disease_prediction,
)

__all__ = [
    "AuthServiceError",
    "EmailAlreadyExistsError",
    "InvalidCredentialsError",
    "InactiveAccountError",
    "normalize_email",
    "get_user_by_email",
    "get_user_by_id",
    "create_user",
    "authenticate_user",
    "issue_access_token",
    "PredictionServiceError",
    "EmptyUploadError",
    "UploadTooLargeError",
    "InvalidImageUploadError",
    "ModelUnavailableError",
    "get_crop_disease_predictor",
    "read_upload_file_limited",
    "run_crop_disease_prediction",
]
