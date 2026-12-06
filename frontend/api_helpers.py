"""Pure-Python helpers for AgroVision Streamlit frontend API & outcome handling."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url(default: str = DEFAULT_API_BASE_URL) -> str:
    """Return normalized backend base URL from AGROVISION_API_URL or default."""
    raw = os.environ.get("AGROVISION_API_URL", default).strip()
    if not raw:
        raw = default
    normalized = raw.rstrip("/")
    if normalized.endswith("/api/v1"):
        normalized = normalized[: -len("/api/v1")].rstrip("/")
    return normalized or default


def classify_screening_outcome(result: dict[str, Any]) -> str:
    """Classify a screening record/response into HEALTHY, DISEASED, or REVIEW_REQUIRED.

    Checks ``status == "ABSTAIN"`` (or ``is_abstained is True``) before
    ``is_healthy`` because backend PredictionResponse always emits a boolean
    ``is_healthy`` even when abstaining.
    """
    if result.get("status") == "ABSTAIN" or result.get("is_abstained") is True:
        return "REVIEW_REQUIRED"

    is_healthy = result.get("is_healthy")
    if is_healthy is True:
        return "HEALTHY"
    if is_healthy is False:
        return "DISEASED"
    return "REVIEW_REQUIRED"


def _safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _format_pydantic_errors(errors: list[Any], fallback: str) -> str:
    messages: list[str] = []
    for err in errors:
        if isinstance(err, dict):
            loc = err.get("loc") or []
            field = str(loc[-1]) if loc else ""
            msg = str(err.get("msg") or "").strip()
            if msg.lower().startswith("value error, "):
                msg = msg[len("value error, ") :].strip()
            if field and field != "body":
                label = field.replace("_", " ").title()
                messages.append(f"{label}: {msg}" if msg else f"Invalid {label}.")
            elif msg:
                messages.append(msg)
        elif isinstance(err, str) and err.strip():
            messages.append(err.strip())
    return " ".join(messages) if messages else fallback


def format_registration_error(response: httpx.Response) -> str:
    """Format backend registration errors (409 string detail or 422 validation list)."""
    payload = _safe_json(response)
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list):
            return _format_pydantic_errors(
                detail,
                "Please check your registration details and try again.",
            )
    return "Registration failed. Please try again."


def format_login_error(response: httpx.Response) -> str:
    """Format backend login errors (401 invalid credentials, 403 inactive account)."""
    payload = _safe_json(response)
    detail_str = ""
    if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
        detail_str = payload["detail"].strip()

    if response.status_code == 403:
        return detail_str or "Your account is inactive. Please contact support."
    if response.status_code == 401:
        return "Invalid email or password."
    return detail_str or "Login failed. Please try again."


def parse_prediction_response(
    response: httpx.Response,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Parse POST /api/v1/predictions/predict response without raising on 4xx/5xx.

    Returns ``(data, None)`` on HTTP 200 with valid JSON, or ``(None, error_info)``
    where ``error_info`` contains ``message``, ``auth_expired``, ``kind``, and
    optional ``reason``.
    """
    payload = _safe_json(response)

    if response.status_code == 200:
        if isinstance(payload, dict):
            return payload, None
        return None, {
            "message": "Received an unexpected response format from the server.",
            "auth_expired": False,
            "kind": "error",
        }

    detail: Any = payload.get("detail") if isinstance(payload, dict) else None
    detail_msg: str | None = None
    detail_reason: str | None = None

    if isinstance(detail, dict):
        raw_msg = detail.get("message")
        if isinstance(raw_msg, str) and raw_msg.strip():
            detail_msg = raw_msg.strip()
        raw_reason = detail.get("reason")
        if isinstance(raw_reason, str) and raw_reason.strip():
            detail_reason = raw_reason.strip()
    elif isinstance(detail, str) and detail.strip():
        detail_msg = detail.strip()
    elif isinstance(detail, list):
        detail_msg = _format_pydantic_errors(detail, "Invalid upload request.")

    if response.status_code == 401:
        return None, {
            "message": "Your session has expired. Please log in again.",
            "auth_expired": True,
            "kind": "error",
        }

    if response.status_code == 403:
        return None, {
            "message": detail_msg or "Your account is not permitted to perform this action.",
            "auth_expired": False,
            "kind": "error",
        }

    if response.status_code == 400:
        return None, {
            "message": detail_msg or "The uploaded file is empty. Please choose a valid leaf image.",
            "auth_expired": False,
            "kind": "warning",
            "reason": detail_reason,
        }

    if response.status_code == 413:
        return None, {
            "message": detail_msg or "The uploaded image exceeds the maximum allowed size.",
            "auth_expired": False,
            "kind": "warning",
            "reason": detail_reason,
        }

    if response.status_code == 415:
        return None, {
            "message": detail_msg or "Unsupported image format. Please upload a JPG, JPEG, PNG, WEBP, or BMP image.",
            "auth_expired": False,
            "kind": "warning",
            "reason": detail_reason,
        }

    if response.status_code == 422:
        if detail_reason == "NO_LEAF_DETECTED":
            return None, {
                "message": detail_msg
                or "No plant leaf was detected in this image. Please upload a clear photo of a crop leaf.",
                "auth_expired": False,
                "kind": "warning",
                "reason": "NO_LEAF_DETECTED",
            }
        return None, {
            "message": detail_msg
            or "The uploaded image could not be validated. Please upload a clear, well-lit leaf photo.",
            "auth_expired": False,
            "kind": "warning",
            "reason": detail_reason,
        }

    if response.status_code == 500:
        return None, {
            "message": "An internal server error occurred while analyzing the image. Please try again.",
            "auth_expired": False,
            "kind": "error",
        }

    if response.status_code == 503:
        return None, {
            "message": "The prediction service is temporarily unavailable. Please try again shortly.",
            "auth_expired": False,
            "kind": "error",
        }

    return None, {
        "message": detail_msg or f"Prediction request failed (HTTP {response.status_code}). Please try again.",
        "auth_expired": False,
        "kind": "error",
    }
