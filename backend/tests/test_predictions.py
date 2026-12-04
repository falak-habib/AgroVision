"""
Automated tests for AgroVision Prediction API (POST /api/v1/predictions/predict).
Covers authentication, image upload validation, abstention, error handling,
singleton model reuse, and real end-to-end CPU inference.
"""

from datetime import timedelta
import io
from pathlib import Path
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.api.deps import get_leaf_detector, get_predictor
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.models.user import User
from backend.app.services.prediction_service import (
    get_crop_disease_predictor,
    get_leaf_presence_detector,
)
from backend.leaf_presence.detector import (
    LeafPresenceArtifactError,
    LeafPresenceDetector,
    LeafPresenceInferenceError,
)
from backend.ml.exceptions import InferenceError, ModelArtifactError
from backend.ml.image_validator import ImageValidator
from backend.ml.predictor import CropDiseasePredictor


def _make_sharp_png_bytes(width: int = 224, height: int = 224) -> bytes:
    """Create a sharp, textured PNG image in memory that passes all quality checks."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 1] = 160
    arr[::4, :, 0] = 70
    arr[:, ::4, 2] = 45
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_mock_predictor(abstain: bool = False) -> MagicMock:
    """Build a lightweight mock CropDiseasePredictor delegating validation to real ImageValidator."""
    validator = ImageValidator()
    mock_pred = MagicMock(spec=CropDiseasePredictor)

    def fake_predict(image_input, validate=True, top_k=3):
        if validate:
            val_res, _ = validator.validate(image_input)
            if not val_res.is_valid:
                return {
                    "status": "INVALID_IMAGE",
                    "reason": val_res.reason,
                    "message": val_res.message,
                    "details": val_res.details,
                }
        if abstain:
            return {
                "status": "ABSTAIN",
                "message": "Confidence (21.5%) is below the diagnostic threshold (30.0%). Unable to reliably identify disease; flagged for specialist referral.",
                "crop": "Tomato",
                "disease": "Early blight",
                "is_healthy": False,
                "confidence": 0.215,
                "class_index": 29,
                "canonical_class": "Tomato__Early_blight",
                "display_name": "Tomato - Early blight",
                "top_candidates": [
                    {
                        "class_index": 29,
                        "canonical_class": "Tomato__Early_blight",
                        "crop": "Tomato",
                        "disease": "Early blight",
                        "is_healthy": False,
                        "display_name": "Tomato - Early blight",
                        "confidence": 0.215,
                    }
                ],
                "abstain_threshold": 0.30,
                "temperature_applied": 0.980577,
                "validation_details": {"width": 224, "height": 224},
            }
        return {
            "status": "PREDICTION_AVAILABLE",
            "message": "Diagnosis successfully predicted.",
            "crop": "Tomato",
            "disease": "Early blight",
            "is_healthy": False,
            "confidence": 0.9234,
            "class_index": 29,
            "canonical_class": "Tomato__Early_blight",
            "display_name": "Tomato - Early blight",
            "top_candidates": [
                {
                    "class_index": 29,
                    "canonical_class": "Tomato__Early_blight",
                    "crop": "Tomato",
                    "disease": "Early blight",
                    "is_healthy": False,
                    "display_name": "Tomato - Early blight",
                    "confidence": 0.9234,
                }
            ],
            "abstain_threshold": 0.30,
            "temperature_applied": 0.980577,
            "validation_details": {"width": 224, "height": 224},
        }

    mock_pred.predict.side_effect = fake_predict
    return mock_pred


@pytest.fixture()
def db_session():
    """Isolated in-memory SQLite database session."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=test_engine)


def _make_mock_leaf_detector(leaf_present: bool = True) -> MagicMock:
    """Build a lightweight mock LeafPresenceDetector."""
    mock_det = MagicMock(spec=LeafPresenceDetector)
    mock_det.threshold = 0.25
    mock_det.predict.return_value = {
        "label": "LEAF_PRESENT" if leaf_present else "NO_LEAF_PRESENT",
        "is_leaf_present": leaf_present,
        "leaf_probability": 0.95 if leaf_present else 0.05,
        "threshold": 0.25,
    }
    return mock_det


@pytest.fixture()
def client(db_session: Session):
    """TestClient wired to isolated DB, mocked predictor, and mocked leaf detector."""
    mock_predictor = _make_mock_predictor(abstain=False)
    mock_leaf_detector = _make_mock_leaf_detector(leaf_present=True)

    def override_get_db():
        yield db_session

    def override_get_predictor():
        return mock_predictor

    def override_get_leaf_detector():
        return mock_leaf_detector

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_predictor] = override_get_predictor
    app.dependency_overrides[get_leaf_detector] = override_get_leaf_detector

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture()
def auth_token(client: TestClient) -> str:
    """Register and authenticate a test user, returning a valid Bearer JWT."""
    client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Predictor Tester",
            "email": "predictor.tester@example.com",
            "password": "StrongPassword123!",
        },
    )
    res = client.post(
        "/api/v1/auth/login",
        data={"username": "predictor.tester@example.com", "password": "StrongPassword123!"},
    )
    return res.json()["access_token"]


# -----------------------------------------------------------------------------
# AUTHENTICATION TESTS
# -----------------------------------------------------------------------------

def test_predict_requires_auth_missing_token(client: TestClient):
    """Requests without Authorization header must return HTTP 401."""
    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 401
    assert res.headers.get("www-authenticate") == "Bearer"


def test_predict_invalid_token_rejected(client: TestClient):
    """Requests with malformed JWT must return HTTP 401."""
    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": "Bearer invalid.token.here"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 401


def test_predict_expired_token_rejected(client: TestClient, db_session: Session):
    """Requests with expired JWT must return HTTP 401."""
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Exp User", "email": "exp.pred@example.com", "password": "Password123!"},
    )
    user = db_session.query(User).filter(User.email == "exp.pred@example.com").first()
    expired_token = create_access_token(subject=user.id, expires_delta=timedelta(seconds=-5))

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {expired_token}"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 401


def test_predict_inactive_user_rejected(client: TestClient, db_session: Session, auth_token: str):
    """Deactivated users must be rejected with HTTP 403."""
    user = db_session.query(User).filter(User.email == "predictor.tester@example.com").first()
    user.is_active = False
    db_session.commit()

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 403


# -----------------------------------------------------------------------------
# IMAGE VALIDATION TESTS
# -----------------------------------------------------------------------------

def test_predict_empty_upload_rejected(client: TestClient, auth_token: str):
    """Empty file upload must return HTTP 400."""
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert res.status_code == 400
    assert res.json()["detail"]["reason"] == "EMPTY_UPLOAD"


def test_predict_corrupted_image_rejected(client: TestClient, auth_token: str):
    """Corrupted image bytes must return HTTP 422."""
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("corrupt.jpg", b"not-a-valid-image-stream", "image/jpeg")},
    )
    assert res.status_code == 422
    assert res.json()["detail"]["reason"] == "CORRUPT_OR_UNREADABLE_IMAGE"


def test_predict_unsupported_image_format_rejected(client: TestClient, auth_token: str):
    """Unsupported image format (e.g. GIF) must return HTTP 415."""
    img = Image.new("RGB", (100, 100), color=(50, 150, 50))
    buf = io.BytesIO()
    img.save(buf, format="GIF")

    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.gif", buf.getvalue(), "image/gif")},
    )
    assert res.status_code == 415
    assert res.json()["detail"]["reason"] == "UNSUPPORTED_IMAGE_FORMAT"


def test_predict_oversized_upload_rejected(client: TestClient, auth_token: str):
    """Uploads exceeding MAX_UPLOAD_SIZE_BYTES must return HTTP 413 without reading full stream."""
    small_limit_settings = Settings(MAX_UPLOAD_SIZE_BYTES=1024)
    app.dependency_overrides[get_settings] = lambda: small_limit_settings

    oversized_bytes = b"x" * 2048
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("big.png", oversized_bytes, "image/png")},
    )
    assert res.status_code == 413
    assert res.json()["detail"]["reason"] == "FILE_TOO_LARGE"


# -----------------------------------------------------------------------------
# PREDICTION & ERROR HANDLING TESTS
# -----------------------------------------------------------------------------

def test_predict_success_response_schema(client: TestClient, auth_token: str):
    """Valid authenticated upload returns structured PredictionResponse."""
    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()

    assert data["status"] == "PREDICTION_AVAILABLE"
    assert data["is_abstained"] is False
    assert data["crop"] == "Tomato"
    assert data["disease"] == "Early blight"
    assert data["is_healthy"] is False
    assert data["class_index"] == 29
    assert data["canonical_class"] == "Tomato__Early_blight"
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["abstain_threshold"] == 0.30
    assert data["temperature_applied"] == pytest.approx(0.980577, rel=1e-4)
    assert len(data["top_candidates"]) >= 1


def test_predict_abstention_response(client: TestClient, auth_token: str):
    """Low-confidence prediction must clearly expose ABSTAIN status and is_abstained=True."""
    abstain_predictor = _make_mock_predictor(abstain=True)
    app.dependency_overrides[get_predictor] = lambda: abstain_predictor

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("uncertain.png", img_bytes, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ABSTAIN"
    assert data["is_abstained"] is True
    assert data["confidence"] < data["abstain_threshold"]
    assert "specialist referral" in data["message"].lower()


def test_predict_model_initialization_failure(client: TestClient, auth_token: str):
    """Model initialization failure returns HTTP 503 without leaking filesystem paths."""
    app.dependency_overrides.pop(get_predictor, None)

    with patch("backend.app.services.prediction_service._predictor_instance", None):
        with patch(
            "backend.app.services.prediction_service.CropDiseasePredictor",
            side_effect=ModelArtifactError("Missing weights at C:/secret/path/model.pt"),
        ):
            img_bytes = _make_sharp_png_bytes()
            res = client.post(
                "/api/v1/predictions/predict",
                headers={"Authorization": f"Bearer {auth_token}"},
                files={"file": ("leaf.png", img_bytes, "image/png")},
            )
            assert res.status_code == 503
            assert "unavailable" in res.json()["detail"].lower()
            assert "C:/secret/path" not in res.text


def test_predict_inference_exception_safe_handling(client: TestClient, auth_token: str):
    """Runtime InferenceError returns HTTP 500 without leaking stack traces or internals."""
    failing_predictor = MagicMock(spec=CropDiseasePredictor)
    failing_predictor.predict.side_effect = InferenceError("CUDA/CPU tensor shape mismatch in layer 18")
    app.dependency_overrides[get_predictor] = lambda: failing_predictor

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 500
    assert res.json()["detail"]["reason"] == "PREDICTION_FAILED"
    assert "layer 18" not in res.text


# -----------------------------------------------------------------------------
# LEAF-PRESENCE GATEKEEPER TESTS
# -----------------------------------------------------------------------------

def test_gatekeeper_leaf_present_calls_disease_predictor(client: TestClient, auth_token: str):
    """Valid leaf image passes the gatekeeper and invokes CropDiseasePredictor."""
    mock_predictor = _make_mock_predictor(abstain=False)
    mock_detector = _make_mock_leaf_detector(leaf_present=True)
    app.dependency_overrides[get_predictor] = lambda: mock_predictor
    app.dependency_overrides[get_leaf_detector] = lambda: mock_detector

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.png", img_bytes, "image/png")},
    )
    assert res.status_code == 200
    assert mock_detector.predict.call_count == 1
    assert mock_predictor.predict.call_count == 1


def test_gatekeeper_no_leaf_rejected_without_calling_predictor(client: TestClient, auth_token: str):
    """No-leaf image is rejected with HTTP 422 NO_LEAF_DETECTED and never invokes CropDiseasePredictor."""
    mock_predictor = _make_mock_predictor(abstain=False)
    mock_detector = _make_mock_leaf_detector(leaf_present=False)
    app.dependency_overrides[get_predictor] = lambda: mock_predictor
    app.dependency_overrides[get_leaf_detector] = lambda: mock_detector

    img_bytes = _make_sharp_png_bytes()
    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("scene.png", img_bytes, "image/png")},
    )
    assert res.status_code == 422
    detail = res.json()["detail"]
    assert detail["reason"] == "NO_LEAF_DETECTED"
    assert "no identifiable" in detail["message"].lower()
    assert mock_detector.predict.call_count == 1
    assert mock_predictor.predict.call_count == 0


def test_gatekeeper_skips_corrupted_upload(client: TestClient, auth_token: str):
    """Corrupted uploads fail technical validation before reaching the leaf detector or predictor."""
    mock_predictor = _make_mock_predictor(abstain=False)
    mock_detector = _make_mock_leaf_detector(leaf_present=True)
    app.dependency_overrides[get_predictor] = lambda: mock_predictor
    app.dependency_overrides[get_leaf_detector] = lambda: mock_detector

    res = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("bad.jpg", b"corrupt-bytes", "image/jpeg")},
    )
    assert res.status_code == 422
    assert res.json()["detail"]["reason"] == "CORRUPT_OR_UNREADABLE_IMAGE"
    assert mock_detector.predict.call_count == 0
    assert mock_predictor.predict.call_count == 0


def test_gatekeeper_initialization_and_inference_errors_safe(client: TestClient, auth_token: str):
    """Leaf-detector artifact or inference failures return 503/500 without leaking internals."""
    app.dependency_overrides.pop(get_leaf_detector, None)
    with patch("backend.app.services.prediction_service._leaf_detector_instance", None):
        with patch(
            "backend.app.services.prediction_service.LeafPresenceDetector",
            side_effect=LeafPresenceArtifactError("Missing at C:/secret/leaf.pt"),
        ):
            res = client.post(
                "/api/v1/predictions/predict",
                headers={"Authorization": f"Bearer {auth_token}"},
                files={"file": ("leaf.png", _make_sharp_png_bytes(), "image/png")},
            )
            assert res.status_code == 503
            assert "C:/secret/leaf.pt" not in res.text

    failing_det = MagicMock(spec=LeafPresenceDetector)
    failing_det.predict.side_effect = LeafPresenceInferenceError("Internal tensor crash in conv2")
    app.dependency_overrides[get_leaf_detector] = lambda: failing_det
    res2 = client.post(
        "/api/v1/predictions/predict",
        headers={"Authorization": f"Bearer {auth_token}"},
        files={"file": ("leaf.png", _make_sharp_png_bytes(), "image/png")},
    )
    assert res2.status_code == 500
    assert res2.json()["detail"]["reason"] == "PREDICTION_FAILED"
    assert "conv2" not in res2.text


# -----------------------------------------------------------------------------
# INTEGRATION & SINGLETON LIFECYCLE TESTS (REAL MODELS)
# -----------------------------------------------------------------------------

def test_singleton_predictor_reused_across_requests():
    """Verify singletons load each model once and reuse the same instance."""
    p1 = get_crop_disease_predictor()
    p2 = get_crop_disease_predictor()
    assert p1 is p2
    assert isinstance(p1, CropDiseasePredictor)

    d1 = get_leaf_presence_detector()
    d2 = get_leaf_presence_detector()
    assert d1 is d2
    assert isinstance(d1, LeafPresenceDetector)
    assert d1.threshold == 0.25


def test_real_model_end_to_end_prediction(db_session: Session):
    """
    End-to-end integration test using the real MobileNetV3-Small leaf-presence gatekeeper
    and the real MobileNetV2 disease classifier on CPU.
    """
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    # Neither get_predictor nor get_leaf_detector is overridden — uses real singletons

    try:
        with TestClient(app) as real_client:
            real_client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Real Integration User",
                    "email": "real.ml@example.com",
                    "password": "Password123!",
                },
            )
            token = real_client.post(
                "/api/v1/auth/login",
                data={"username": "real.ml@example.com", "password": "Password123!"},
            ).json()["access_token"]

            # 1. Synthetic striped PNG should be rejected by real MobileNetV3-Small gatekeeper
            non_leaf_res = real_client.post(
                "/api/v1/predictions/predict",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": ("synthetic.png", _make_sharp_png_bytes(224, 224), "image/png")},
            )
            assert non_leaf_res.status_code == 422
            assert non_leaf_res.json()["detail"]["reason"] == "NO_LEAF_DETECTED"

            # 2. Real leaf photograph should pass gatekeeper and return MobileNetV2 PredictionResponse
            sample_leaf = Path("backend/leaf_presence/datasets/LEAF_PRESENT/lp_00001.jpg")
            assert sample_leaf.exists(), "Sample leaf image missing for integration test"
            res = real_client.post(
                "/api/v1/predictions/predict",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": ("real_leaf.jpg", sample_leaf.read_bytes(), "image/jpeg")},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["status"] in ("PREDICTION_AVAILABLE", "ABSTAIN")
            assert isinstance(data["is_abstained"], bool)
            assert 0 <= data["class_index"] <= 37
            assert 0.0 <= data["confidence"] <= 1.0
            assert len(data["top_candidates"]) == 3
            assert data["temperature_applied"] == pytest.approx(0.980577, rel=1e-4)
            assert data["abstain_threshold"] == 0.30
    finally:
        app.dependency_overrides.clear()
