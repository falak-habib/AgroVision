"""
Automated unit tests for the AgroVision standalone baseline evaluation system.
Covers manifest loading, error handling, null preservation, split separation,
classification/crop/FAR/FRR/ECE/attribute metrics, and result serialization.
Uses lightweight synthetic fixtures without requiring the external dataset or real model.
"""

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image
import pytest

from backend.ml_evaluation.evaluator.calibration import compute_ece, compute_msp_ood_auroc
from backend.ml_evaluation.evaluator.inference import BaselineInferenceAdapter
from backend.ml_evaluation.evaluator.metrics import (
    compute_all_metrics,
    compute_attribute_metrics,
    compute_classification_metrics,
    compute_crop_metrics,
    compute_far_metrics,
    compute_frr_metrics,
)
from backend.ml_evaluation.evaluator.runner import evaluate_split, load_manifest, parse_nullable_bool


def _write_csv(path: Path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def test_manifest_loading_valid_and_invalid(tmp_path: Path):
    """Verify valid manifest loads and missing/invalid manifests raise clear errors."""
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        load_manifest(missing)

    bad_csv = tmp_path / "bad.csv"
    _write_csv(bad_csv, ["image_id", "category"], [{"image_id": "1", "category": "HEALTHY_LEAF"}])
    with pytest.raises(ValueError):
        load_manifest(bad_csv)

    good_cols = [
        "image_id", "relative_image_path", "category", "ground_truth_crop",
        "ground_truth_disease", "canonical_class", "is_healthy", "is_supported_crop", "source_dataset",
    ]
    good_csv = tmp_path / "good.csv"
    _write_csv(good_csv, good_cols, [{
        "image_id": "1", "relative_image_path": "a.jpg", "category": "HEALTHY_LEAF",
        "ground_truth_crop": "Tomato", "ground_truth_disease": "Healthy",
        "canonical_class": "Tomato__healthy", "is_healthy": "true",
        "is_supported_crop": "true", "source_dataset": "Test",
    }])
    rows = load_manifest(good_csv)
    assert len(rows) == 1


def test_nullable_bool_preserves_unknown():
    """Ensure empty/unknown strings remain None rather than becoming False."""
    assert parse_nullable_bool("true") is True
    assert parse_nullable_bool("false") is False
    assert parse_nullable_bool("") is None
    assert parse_nullable_bool(None) is None


def test_missing_corrupt_and_inference_failure_handling(tmp_path: Path):
    """Verify adapter handles missing files, INVALID_IMAGE, and runtime exceptions gracefully."""
    mock_pred = MagicMock()
    adapter = BaselineInferenceAdapter(predictor=mock_pred)

    # 1. Missing image
    res_missing = adapter.evaluate_image(tmp_path / "does_not_exist.jpg")
    assert res_missing["prediction_status"] == "ERROR"
    assert "not found" in res_missing["error"].lower()

    # 2. Corrupt / INVALID_IMAGE
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-an-image")
    mock_pred.predict.return_value = {
        "status": "INVALID_IMAGE",
        "reason": "CORRUPT_OR_UNREADABLE_IMAGE",
        "message": "Corrupt image",
    }
    res_invalid = adapter.evaluate_image(bad_file)
    assert res_invalid["prediction_status"] == "INVALID_IMAGE"
    assert "CORRUPT_OR_UNREADABLE_IMAGE" in res_invalid["error"]

    # 3. Runtime exception
    mock_pred.predict.side_effect = RuntimeError("Simulated tensor failure")
    res_err = adapter.evaluate_image(bad_file)
    assert res_err["prediction_status"] == "ERROR"
    assert "RuntimeError" in res_err["error"]


def test_evaluate_split_serialization_and_null_preservation(tmp_path: Path):
    """Verify end-to-end split runner serializes CSV/JSONL/summary and preserves nulls."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    img_path = ds_dir / "leaf.png"
    Image.new("RGB", (100, 100), color=(30, 180, 40)).save(img_path)

    cols = [
        "image_id", "relative_image_path", "category", "ground_truth_crop",
        "ground_truth_disease", "canonical_class", "is_healthy", "is_supported_crop",
        "source_dataset", "has_person",
    ]
    manifest = tmp_path / "dev.csv"
    _write_csv(manifest, cols, [
        {
            "image_id": "img_1", "relative_image_path": "leaf.png", "category": "HEALTHY_LEAF",
            "ground_truth_crop": "Tomato", "ground_truth_disease": "Healthy",
            "canonical_class": "Tomato__healthy", "is_healthy": "true",
            "is_supported_crop": "true", "source_dataset": "Unit", "has_person": "",
        },
        {
            "image_id": "img_2", "relative_image_path": "missing.png", "category": "UNRELATED_NO_LEAF",
            "ground_truth_crop": "", "ground_truth_disease": "",
            "canonical_class": "", "is_healthy": "",
            "is_supported_crop": "false", "source_dataset": "Unit", "has_person": "true",
        },
    ])

    mock_pred = MagicMock()
    mock_pred.predict.return_value = {
        "status": "PREDICTION_AVAILABLE",
        "crop": "Tomato",
        "disease": "Healthy",
        "canonical_class": "Tomato__healthy",
        "class_index": 37,
        "confidence": 0.95,
        "top_candidates": [],
    }
    adapter = BaselineInferenceAdapter(predictor=mock_pred)
    out_dir = tmp_path / "out"
    summary = evaluate_split("dev", manifest, ds_dir, out_dir, adapter)

    assert (out_dir / "per_image_results.jsonl").exists()
    assert (out_dir / "per_image_results.csv").exists()
    assert (out_dir / "summary.json").exists()

    jsonl_lines = [json.loads(line) for line in (out_dir / "per_image_results.jsonl").read_text().splitlines()]
    assert jsonl_lines[0]["visual_attributes"]["has_person"] is None
    assert jsonl_lines[1]["true_crop"] is None
    assert jsonl_lines[1]["prediction_status"] == "ERROR"
    assert summary["overview"]["total_records"] == 2


def test_classification_crop_far_frr_ece_and_attributes():
    """Verify exact mathematical correctness of all evaluation metric functions."""
    records = [
        # 1. Correct supported disease
        {
            "category": "SUPPORTED_DISEASE_LEAF", "true_crop": "Tomato", "true_class": "Tomato__Early_blight",
            "is_supported_crop": True, "predicted_crop": "Tomato", "predicted_class": "Tomato__Early_blight",
            "confidence": 0.90, "prediction_status": "PREDICTION_AVAILABLE",
            "visual_attributes": {"has_complex_background": True, "has_person": None},
        },
        # 2. Cross-crop misclassification (Tomato -> Pepper, bell)
        {
            "category": "SUPPORTED_DISEASE_LEAF", "true_crop": "Tomato", "true_class": "Tomato__Early_blight",
            "is_supported_crop": True, "predicted_crop": "Pepper, bell", "predicted_class": "Pepper,_bell__Bacterial_spot",
            "confidence": 0.70, "prediction_status": "PREDICTION_AVAILABLE",
            "visual_attributes": {"has_complex_background": True, "has_person": None},
        },
        # 3. Valid healthy leaf abstained (FRR)
        {
            "category": "HEALTHY_LEAF", "true_crop": "Apple", "true_class": "Apple__healthy",
            "is_supported_crop": True, "predicted_crop": "Apple", "predicted_class": "Apple__healthy",
            "confidence": 0.25, "prediction_status": "ABSTAIN",
            "visual_attributes": {"has_complex_background": False, "has_person": None},
        },
        # 4. Unrelated image falsely accepted (FAR)
        {
            "category": "UNRELATED_NO_LEAF", "true_crop": None, "true_class": None,
            "is_supported_crop": False, "predicted_crop": "Strawberry", "predicted_class": "Strawberry__Leaf_scorch",
            "confidence": 0.80, "prediction_status": "PREDICTION_AVAILABLE",
            "visual_attributes": {"has_complex_background": True, "has_person": True},
        },
        # 5. Multi-plant scene abstained
        {
            "category": "MULTI_PLANT_SCENE", "true_crop": "Cotton", "true_class": None,
            "is_supported_crop": False, "predicted_crop": "Corn", "predicted_class": "Corn_(maize)__healthy",
            "confidence": 0.20, "prediction_status": "ABSTAIN",
            "visual_attributes": {"has_complex_background": True, "has_person": None},
        },
    ]

    cls_m = compute_classification_metrics(records)
    assert cls_m["n_valid_labelled"] == 3
    assert cls_m["correct"] == 1
    assert cls_m["abstained"] == 1
    assert cls_m["accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert len(cls_m["confusion_matrix"]) == len(cls_m["confusion_matrix_labels"])

    crop_m = compute_crop_metrics(records)
    assert crop_m["n"] == 3
    assert crop_m["wrong_crop_accepted"] == 1
    assert crop_m["top_cross_crop_errors"][0]["predicted_crop"] == "Pepper, bell"

    far_m = compute_far_metrics(records)
    assert far_m["UNRELATED_NO_LEAF"]["far"] == 1.0
    assert far_m["MULTI_PLANT_SCENE"]["far"] == 0.0
    assert far_m["combined_unsuitable_no_isolated_leaf"]["far"] == 0.5

    frr_m = compute_frr_metrics(records)
    assert frr_m["SUPPORTED_DISEASE_LEAF"]["frr"] == 0.0
    assert frr_m["HEALTHY_LEAF"]["frr"] == 1.0
    assert frr_m["combined_valid_supported_leaf"]["frr"] == pytest.approx(1 / 3, abs=1e-4)

    ece_res = compute_ece([0.90, 0.70, 0.25], [1, 0, 0], num_bins=15)
    assert ece_res["n"] == 3
    assert ece_res["ece"] is not None

    auroc = compute_msp_ood_auroc([0.90, 0.70, 0.25], [0.80, 0.20])
    assert auroc is not None

    attr_m = compute_attribute_metrics(records)
    assert attr_m["has_person"]["true"]["n"] == 1
    assert attr_m["has_person"]["false"]["n"] == 0  # Nulls not coerced to false!

    full = compute_all_metrics(records)
    assert "classification" in full and "ood_auroc" in full


def test_ambiguous_labels_excluded_from_disease_but_included_in_crop():
    """Ambiguous disease labels (true_class=None, valid true_crop) are excluded from disease acc but included in crop acc."""
    records = [
        {
            "category": "SUPPORTED_DISEASE_LEAF", "true_crop": "Corn", "true_class": "Corn_(maize)__Common_rust_",
            "is_supported_crop": True, "predicted_crop": "Corn", "predicted_class": "Corn_(maize)__Common_rust_",
            "confidence": 0.90, "prediction_status": "PREDICTION_AVAILABLE",
        },
        {
            "category": "FIELD_COMPLEX_BACKGROUND", "true_crop": "Corn", "true_class": None,
            "is_supported_crop": True, "predicted_crop": "Corn", "predicted_class": "Corn_(maize)__healthy",
            "confidence": 0.80, "prediction_status": "PREDICTION_AVAILABLE",
        },
        {
            "category": "FIELD_COMPLEX_BACKGROUND", "true_crop": "Corn", "true_class": None,
            "is_supported_crop": True, "predicted_crop": None, "predicted_class": None,
            "confidence": None, "prediction_status": "INVALID_IMAGE",
        },
    ]
    cls_m = compute_classification_metrics(records)
    assert cls_m["total_supported_records"] == 3
    assert cls_m["supported_invalid_image_rejected"] == 1
    assert cls_m["supported_evaluated"] == 2
    assert cls_m["excluded_ambiguous_disease"] == 1
    assert cls_m["n_valid_labelled"] == 1
    assert cls_m["accuracy"] == 1.0

    crop_m = compute_crop_metrics(records)
    assert crop_m["n"] == 2
    assert crop_m["correct_crop"] == 2
    assert crop_m["crop_accuracy"] == 1.0


def test_conditional_vs_end_to_end_far_and_frr():
    """Verify Conditional vs End-to-End FAR/FRR and that ERRORs do not count as abstentions."""
    records = [
        # Negative category: 1 accepted, 1 abstained, 1 INVALID_IMAGE -> Cond FAR = 0.50, E2E FAR = 1/3
        {"category": "UNSUPPORTED_CROP", "prediction_status": "PREDICTION_AVAILABLE"},
        {"category": "UNSUPPORTED_CROP", "prediction_status": "ABSTAIN"},
        {"category": "UNSUPPORTED_CROP", "prediction_status": "INVALID_IMAGE"},
        # Valid category: 1 correct, 1 abstained, 1 INVALID_IMAGE, 1 ERROR -> Cond FRR = 1/2, E2E Rej = 2/4
        {"category": "SUPPORTED_DISEASE_LEAF", "true_class": "Tomato__healthy", "predicted_class": "Tomato__healthy", "prediction_status": "PREDICTION_AVAILABLE"},
        {"category": "SUPPORTED_DISEASE_LEAF", "true_class": "Tomato__healthy", "predicted_class": "Tomato__healthy", "prediction_status": "ABSTAIN"},
        {"category": "SUPPORTED_DISEASE_LEAF", "true_class": "Tomato__healthy", "predicted_class": None, "prediction_status": "INVALID_IMAGE"},
        {"category": "SUPPORTED_DISEASE_LEAF", "true_class": "Tomato__healthy", "predicted_class": None, "prediction_status": "ERROR"},
    ]
    far_m = compute_far_metrics(records)["UNSUPPORTED_CROP"]
    assert far_m["conditional_far"] == pytest.approx(0.5, abs=1e-4)
    assert far_m["end_to_end_far"] == pytest.approx(1 / 3, abs=1e-4)

    frr_m = compute_frr_metrics(records)["SUPPORTED_DISEASE_LEAF"]
    assert frr_m["abstentions"] == 1
    assert frr_m["errors"] == 1
    assert frr_m["conditional_frr"] == pytest.approx(0.5, abs=1e-4)
    assert frr_m["end_to_end_rejection_rate"] == pytest.approx(0.5, abs=1e-4)


def test_ece_with_incorrect_predictions_and_abstentions():
    """Verify ECE uses underlying predicted_class & confidence for abstentions and handles incorrect predictions."""
    # Pure compute_ece with 1 correct (0.9) and 1 incorrect (0.8): ECE = 0.5*|1-0.9| + 0.5*|0-0.8| = 0.45
    ece_manual = compute_ece([0.9, 0.8], [1, 0], num_bins=15)
    assert ece_manual["ece"] == pytest.approx(0.45, abs=1e-6)

    records = [
        # Accepted, incorrect (conf 0.8)
        {
            "category": "SUPPORTED_DISEASE_LEAF", "true_crop": "Tomato", "true_class": "Tomato__Early_blight",
            "is_supported_crop": True, "predicted_crop": "Tomato", "predicted_class": "Tomato__Late_blight",
            "confidence": 0.80, "prediction_status": "PREDICTION_AVAILABLE",
        },
        # Abstained, but underlying top-1 predicted_class matches true_class (conf 0.25)
        {
            "category": "HEALTHY_LEAF", "true_crop": "Apple", "true_class": "Apple__healthy",
            "is_supported_crop": True, "predicted_crop": "Apple", "predicted_class": "Apple__healthy",
            "confidence": 0.25, "prediction_status": "ABSTAIN",
        },
    ]
    full = compute_all_metrics(records)
    # All evaluated: 0.5 * |0 - 0.80| + 0.5 * |1 - 0.25| = 0.40 + 0.375 = 0.775
    assert full["calibration"]["all_evaluated_valid_leaves"]["n"] == 2
    assert full["calibration"]["all_evaluated_valid_leaves"]["ece"] == pytest.approx(0.775, abs=1e-6)
    # Accepted-only excludes abstention: 1.0 * |0 - 0.80| = 0.80
    assert full["calibration"]["accepted_only_valid_leaves"]["n"] == 1
    assert full["calibration"]["accepted_only_valid_leaves"]["ece"] == pytest.approx(0.80, abs=1e-6)


def test_msp_ood_auroc_direction_ties_and_edge_cases():
    """Verify OOD score = 1 - MSP (OOD positive), tie handling, and empty edge cases."""
    # Empty inputs -> None
    assert compute_msp_ood_auroc([], [0.5]) is None
    assert compute_msp_ood_auroc([0.5], []) is None

    # Perfect separation: in-domain high MSP [0.9, 0.8], OOD low MSP [0.2, 0.1] -> OOD scores [0.8, 0.9] > [0.1, 0.2] -> 1.0
    assert compute_msp_ood_auroc([0.9, 0.8], [0.2, 0.1]) == 1.0

    # Inverted separation: OOD has higher MSP than in-domain -> 0.0
    assert compute_msp_ood_auroc([0.2, 0.1], [0.9, 0.8]) == 0.0

    # Exact ties -> 0.5
    assert compute_msp_ood_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5

    # Mixed with partial tie: in=[0.8, 0.5], ood=[0.5, 0.2]
    # OOD scores pos=[0.5, 0.8], in-domain neg=[0.2, 0.5]:
    # (0.5>0.2)=1, (0.5==0.5)=0.5, (0.8>0.2)=1, (0.8>0.5)=1 -> 3.5/4 = 0.875
    assert compute_msp_ood_auroc([0.8, 0.5], [0.5, 0.2]) == 0.875
