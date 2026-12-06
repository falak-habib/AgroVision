"""Unit tests for AgroVision frontend pure-Python helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_helpers import (  # noqa: E402
    DEFAULT_API_BASE_URL,
    classify_screening_outcome,
    format_login_error,
    format_registration_error,
    get_api_base_url,
    parse_prediction_response,
)


def _mock_response(status_code: int, json_body=None, text: str = "") -> httpx.Response:
    request = httpx.Request("POST", "http://127.0.0.1:8000/api/v1/predictions/predict")
    if json_body is not None:
        return httpx.Response(status_code=status_code, json=json_body, request=request)
    return httpx.Response(status_code=status_code, text=text, request=request)


def test_get_api_base_url_defaults_and_normalizes(monkeypatch):
    monkeypatch.delenv("AGROVISION_API_URL", raising=False)
    assert get_api_base_url() == DEFAULT_API_BASE_URL

    monkeypatch.setenv("AGROVISION_API_URL", " https://api.agrovision.example.com/ ")
    assert get_api_base_url() == "https://api.agrovision.example.com"

    monkeypatch.setenv("AGROVISION_API_URL", "https://api.agrovision.example.com/api/v1/")
    assert get_api_base_url() == "https://api.agrovision.example.com"

    monkeypatch.setenv("AGROVISION_API_URL", "   ")
    assert get_api_base_url() == DEFAULT_API_BASE_URL


def test_classify_screening_outcome_handles_abstain_before_is_healthy():
    assert (
        classify_screening_outcome(
            {"status": "ABSTAIN", "is_abstained": True, "is_healthy": False}
        )
        == "REVIEW_REQUIRED"
    )
    assert (
        classify_screening_outcome(
            {"status": "ABSTAIN", "is_abstained": False, "is_healthy": True}
        )
        == "REVIEW_REQUIRED"
    )
    assert (
        classify_screening_outcome(
            {"status": "PREDICTION_AVAILABLE", "is_abstained": False, "is_healthy": True}
        )
        == "HEALTHY"
    )
    assert (
        classify_screening_outcome(
            {"status": "PREDICTION_AVAILABLE", "is_abstained": False, "is_healthy": False}
        )
        == "DISEASED"
    )


def test_parse_prediction_response_200():
    payload = {"status": "PREDICTION_AVAILABLE", "is_healthy": True, "crop": "Tomato"}
    data, error = parse_prediction_response(_mock_response(200, payload))
    assert error is None
    assert data == payload


def test_parse_prediction_response_401_expires_session():
    data, error = parse_prediction_response(
        _mock_response(401, {"detail": "Could not validate credentials"})
    )
    assert data is None
    assert error is not None
    assert error["auth_expired"] is True
    assert error["kind"] == "error"


def test_parse_prediction_response_422_no_leaf_detected():
    data, error = parse_prediction_response(
        _mock_response(
            422,
            {
                "detail": {
                    "reason": "NO_LEAF_DETECTED",
                    "message": "No plant leaf was detected in the uploaded image.",
                }
            },
        )
    )
    assert data is None
    assert error is not None
    assert error["auth_expired"] is False
    assert error["kind"] == "warning"
    assert error["reason"] == "NO_LEAF_DETECTED"
    assert "No plant leaf was detected" in error["message"]


def test_parse_prediction_response_422_image_validator_reason():
    data, error = parse_prediction_response(
        _mock_response(
            422,
            {
                "detail": {
                    "reason": "IMAGE_TOO_BLURRY",
                    "message": "Image is too blurry for reliable prediction.",
                }
            },
        )
    )
    assert data is None
    assert error is not None
    assert error["kind"] == "warning"
    assert error["reason"] == "IMAGE_TOO_BLURRY"
    assert "blurry" in error["message"].lower()


def test_parse_prediction_response_400_403_413_415_500_503():
    for code, expected_kind in [
        (400, "warning"),
        (403, "error"),
        (413, "warning"),
        (415, "warning"),
        (500, "error"),
        (503, "error"),
    ]:
        data, error = parse_prediction_response(
            _mock_response(code, {"detail": {"message": f"msg {code}"}})
        )
        assert data is None
        assert error is not None
        assert error["auth_expired"] is False
        assert error["kind"] == expected_kind
        assert "Traceback" not in error["message"]


def test_format_registration_error_409_and_422():
    conflict = _mock_response(409, {"detail": "An account with this email already exists."})
    assert format_registration_error(conflict) == "An account with this email already exists."

    validation = _mock_response(
        422,
        {
            "detail": [
                {
                    "loc": ["body", "email"],
                    "msg": "value is not a valid email address",
                    "type": "value_error",
                },
                {
                    "loc": ["body", "password"],
                    "msg": "String should have at least 8 characters",
                    "type": "string_too_short",
                },
            ]
        },
    )
    formatted = format_registration_error(validation)
    assert "Email:" in formatted
    assert "Password:" in formatted
    assert "String should have at least 8 characters" in formatted


def test_format_login_error():
    assert format_login_error(_mock_response(401, {"detail": "Incorrect credentials"})) == "Invalid email or password."
    assert format_login_error(_mock_response(403, {"detail": "Inactive user account."})) == "Inactive user account."


def test_parse_prediction_response_non_json_and_list_422():
    data_200, err_200 = parse_prediction_response(_mock_response(200, text="<html>oops</html>"))
    assert data_200 is None
    assert err_200 is not None and err_200["kind"] == "error"

    data_503, err_503 = parse_prediction_response(_mock_response(503, text="Bad Gateway"))
    assert data_503 is None
    assert err_503 is not None and err_503["kind"] == "error"
    assert "Bad Gateway" not in err_503["message"]

    data_422, err_422 = parse_prediction_response(
        _mock_response(
            422,
            {"detail": [{"loc": ["body", "file"], "msg": "Field required"}]},
        )
    )
    assert data_422 is None
    assert err_422 is not None and err_422["kind"] == "warning"
    assert "File: Field required" in err_422["message"]
