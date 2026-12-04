"""
Incremental inference adapter wrapping the existing CropDiseasePredictor.
Preserves all original model weights, preprocessing, temperature scaling,
class mappings, and abstention behavior without modification.
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional

from backend.ml.predictor import CropDiseasePredictor


class BaselineInferenceAdapter:
    """Loads CropDiseasePredictor once on CPU and runs incremental per-image inference."""

    def __init__(self, predictor: Optional[CropDiseasePredictor] = None):
        self.predictor = predictor if predictor is not None else CropDiseasePredictor()

    def evaluate_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Read a single image from disk as bytes and invoke CropDiseasePredictor.predict().
        Gracefully catches missing/corrupt/unexpected errors so evaluation never aborts.
        """
        if not image_path.exists():
            return {
                "prediction_status": "ERROR",
                "predicted_crop": None,
                "predicted_disease": None,
                "predicted_class": None,
                "class_index": None,
                "confidence": None,
                "top_candidates": [],
                "inference_time_ms": 0.0,
                "error": f"Image file not found: {image_path}",
            }

        t0 = time.perf_counter()
        try:
            image_bytes = image_path.read_bytes()
            raw = self.predictor.predict(image_bytes, validate=True, top_k=3)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "prediction_status": "ERROR",
                "predicted_crop": None,
                "predicted_disease": None,
                "predicted_class": None,
                "class_index": None,
                "confidence": None,
                "top_candidates": [],
                "inference_time_ms": elapsed_ms,
                "error": f"{type(exc).__name__}: {exc}",
            }

        status = raw.get("status", "ERROR")
        if status == "INVALID_IMAGE":
            return {
                "prediction_status": "INVALID_IMAGE",
                "predicted_crop": None,
                "predicted_disease": None,
                "predicted_class": None,
                "class_index": None,
                "confidence": None,
                "top_candidates": [],
                "inference_time_ms": elapsed_ms,
                "error": f"{raw.get('reason', 'INVALID_IMAGE')}: {raw.get('message', '')}",
            }

        return {
            "prediction_status": status,
            "predicted_crop": raw.get("crop"),
            "predicted_disease": raw.get("disease"),
            "predicted_class": raw.get("canonical_class"),
            "class_index": raw.get("class_index"),
            "confidence": raw.get("confidence"),
            "top_candidates": raw.get("top_candidates", []),
            "inference_time_ms": elapsed_ms,
            "error": None,
        }
