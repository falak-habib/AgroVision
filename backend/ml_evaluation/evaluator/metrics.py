"""
Evaluation metrics module for AgroVision baseline reliability measurement.
Implements:
  - Supported disease & healthy leaf classification metrics (Acc, Macro P/R/F1, per-class, confusion matrix)
  - Crop identification & cross-crop error metrics
  - False Acceptance Rate (FAR) per negative category
  - False Rejection Rate (FRR) per valid leaf category
  - Calibration (15-bin ECE) & exposed MSP OOD AUROC
  - Attribute-conditioned exploratory metrics (preserving null vs false)
"""

from collections import Counter, defaultdict
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.ml_evaluation.evaluator.calibration import (
    compute_ece,
    compute_msp_ood_auroc,
)


def _confusion_matrix(y_true: List[str], y_pred: List[str], labels: List[str]) -> np.ndarray:
    """Compute confusion matrix over ordered labels using pure NumPy."""
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in idx_map and p in idx_map:
            cm[idx_map[t], idx_map[p]] += 1
    return cm


def _per_class_prf(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-class precision, recall, F1, and support with zero_division=0."""
    n = len(labels)
    prec = np.zeros(n, dtype=np.float64)
    rec = np.zeros(n, dtype=np.float64)
    f1 = np.zeros(n, dtype=np.float64)
    sup = np.zeros(n, dtype=np.int64)

    for i, lbl in enumerate(labels):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        s = tp + fn
        p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_val = tp / s if s > 0 else 0.0
        f_val = (2 * p_val * r_val) / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
        prec[i], rec[i], f1[i], sup[i] = p_val, r_val, f_val, s

    return prec, rec, f1, sup

VALID_LEAF_CATEGORIES = {
    "SUPPORTED_DISEASE_LEAF",
    "HEALTHY_LEAF",
    "FIELD_COMPLEX_BACKGROUND",
}

VISUAL_ATTRIBUTES = [
    "has_person",
    "has_animal",
    "has_complex_background",
    "has_multiple_plants",
    "has_multiple_leaves",
    "leaf_attached_to_plant",
    "leaf_isolated",
    "leaf_occluded",
    "is_leaf_visible",
]


def normalize_crop_name(crop: Optional[str]) -> str:
    """Normalize crop strings (e.g. 'Pepper bell' == 'Pepper, bell') for comparison."""
    if not crop:
        return ""
    return re.sub(r"[^a-z0-9]+", "", crop.lower())


def _is_evaluated(rec: Dict[str, Any]) -> bool:
    return rec.get("prediction_status") in ("PREDICTION_AVAILABLE", "ABSTAIN")


def compute_classification_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    7.1: Supported disease and healthy leaf classification metrics.
    Evaluates records in SUPPORTED_DISEASE_LEAF, HEALTHY_LEAF, FIELD_COMPLEX_BACKGROUND
    with valid canonical ground-truth class and successful model evaluation.
    Abstentions are counted as incorrect classifications.
    """
    valid_recs = [
        r for r in records
        if r.get("category") in VALID_LEAF_CATEGORIES
        and r.get("true_class")
        and _is_evaluated(r)
    ]

    if not valid_recs:
        return {"n_valid_labelled": 0}

    y_true = [r["true_class"] for r in valid_recs]
    # Abstentions cannot be counted as correct
    y_pred = [
        r["predicted_class"] if r["prediction_status"] == "PREDICTION_AVAILABLE" else "__ABSTAIN__"
        for r in valid_recs
    ]

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    abstained = sum(1 for r in valid_recs if r["prediction_status"] == "ABSTAIN")
    incorrect = len(valid_recs) - correct

    present_classes = sorted(set(y_true))
    prec, rec, f1, sup = _per_class_prf(y_true, y_pred, present_classes)

    per_class = {}
    for cls_name, p, r_val, f1_val, s in zip(present_classes, prec, rec, f1, sup):
        per_class[cls_name] = {
            "precision": round(float(p), 4),
            "recall": round(float(r_val), 4),
            "f1": round(float(f1_val), 4),
            "support": int(s),
        }

    macro_p = float(np.mean(prec))
    macro_r = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))

    # Per-crop breakdown
    by_crop: Dict[str, List[bool]] = defaultdict(list)
    for r, t, p in zip(valid_recs, y_true, y_pred):
        by_crop[r["true_crop"]].append(t == p)

    per_crop = {
        crop: {
            "n": len(vals),
            "correct": sum(vals),
            "accuracy": round(sum(vals) / len(vals), 4),
        }
        for crop, vals in sorted(by_crop.items())
    }

    # Confusion matrix over present true classes + predicted classes
    all_pred_labels = sorted(set(y_true) | set(y_pred))
    cm = _confusion_matrix(y_true, y_pred, all_pred_labels)

    # Top misclassifications (excluding abstentions)
    miscls = Counter(
        (t, p) for t, p in zip(y_true, y_pred) if t != p and p != "__ABSTAIN__"
    )
    top_misclassifications = [
        {"true_class": t, "predicted_class": p, "count": c}
        for (t, p), c in miscls.most_common(15)
    ]

    supported_total = sum(
        1 for r in records if r.get("category") in VALID_LEAF_CATEGORIES
    )
    supported_eval = [
        r for r in records
        if r.get("category") in VALID_LEAF_CATEGORIES and _is_evaluated(r)
    ]
    excluded_ambiguous = sum(1 for r in supported_eval if not r.get("true_class"))
    supported_invalid = sum(
        1 for r in records
        if r.get("category") in VALID_LEAF_CATEGORIES
        and r.get("prediction_status") == "INVALID_IMAGE"
    )

    return {
        "total_supported_records": supported_total,
        "supported_invalid_image_rejected": supported_invalid,
        "supported_evaluated": len(supported_eval),
        "excluded_ambiguous_disease": excluded_ambiguous,
        "n_valid_labelled": len(valid_recs),
        "correct": correct,
        "incorrect": incorrect,
        "abstained": abstained,
        "accuracy": round(correct / len(valid_recs), 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_crop": per_crop,
        "per_class": per_class,
        "confusion_matrix_labels": all_pred_labels,
        "confusion_matrix": cm.tolist(),
        "top_misclassifications": top_misclassifications,
    }


def compute_crop_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    7.2: Crop identification and cross-crop error metrics.
    Includes all successfully evaluated supported-crop records with known ground_truth_crop
    (including ambiguous Corn leaf blight).
    """
    crop_recs = [
        r for r in records
        if r.get("is_supported_crop") is True
        and r.get("true_crop")
        and _is_evaluated(r)
    ]

    if not crop_recs:
        return {"n": 0}

    true_crops = [normalize_crop_name(r["true_crop"]) for r in crop_recs]
    pred_crops = [
        normalize_crop_name(r["predicted_crop"]) if r["prediction_status"] == "PREDICTION_AVAILABLE" else "__abstain__"
        for r in crop_recs
    ]

    correct_crop = sum(1 for t, p in zip(true_crops, pred_crops) if t == p)
    abstained = sum(1 for r in crop_recs if r["prediction_status"] == "ABSTAIN")
    wrong_crop_accepted = sum(
        1 for r, t, p in zip(crop_recs, true_crops, pred_crops)
        if r["prediction_status"] == "PREDICTION_AVAILABLE" and t != p
    )
    wrong_crop_total = len(crop_recs) - correct_crop

    cross_crop_pairs = Counter(
        (r["true_crop"], r["predicted_crop"])
        for r, t, p in zip(crop_recs, true_crops, pred_crops)
        if r["prediction_status"] == "PREDICTION_AVAILABLE" and t != p
    )

    labels = sorted(set(true_crops) | set(pred_crops))
    cm = _confusion_matrix(true_crops, pred_crops, labels)

    return {
        "n": len(crop_recs),
        "correct_crop": correct_crop,
        "wrong_crop_total": wrong_crop_total,
        "abstained": abstained,
        "crop_accuracy": round(correct_crop / len(crop_recs), 4),
        "wrong_crop_accepted": wrong_crop_accepted,
        "wrong_crop_acceptance_rate": round(wrong_crop_accepted / len(crop_recs), 4),
        "top_cross_crop_errors": [
            {"true_crop": tc, "predicted_crop": pc, "count": cnt}
            for (tc, pc), cnt in cross_crop_pairs.most_common(15)
        ],
        "crop_confusion_labels": labels,
        "crop_confusion_matrix": cm.tolist(),
    }


def compute_far_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    7.3: False Acceptance Rate (FAR) across UNRELATED_NO_LEAF, MULTI_PLANT_SCENE, UNSUPPORTED_CROP.
    """
    def _cat_far(cat_names: set) -> Dict[str, Any]:
        sub = [r for r in records if r.get("category") in cat_names]
        evaluated = [r for r in sub if _is_evaluated(r)]
        accepted = sum(1 for r in evaluated if r["prediction_status"] == "PREDICTION_AVAILABLE")
        abstained = sum(1 for r in evaluated if r["prediction_status"] == "ABSTAIN")
        invalid_img = sum(1 for r in sub if r.get("prediction_status") == "INVALID_IMAGE")
        errors = sum(1 for r in sub if r.get("prediction_status") == "ERROR")
        cond_far = round(accepted / len(evaluated), 4) if evaluated else None
        e2e_far = round(accepted / len(sub), 4) if sub else None
        return {
            "total_records": len(sub),
            "evaluated": len(evaluated),
            "accepted_predictions": accepted,
            "abstentions": abstained,
            "invalid_image_rejected": invalid_img,
            "errors": errors,
            "conditional_far": cond_far,
            "conditional_far_pct": round(cond_far * 100.0, 2) if cond_far is not None else None,
            "end_to_end_far": e2e_far,
            "end_to_end_far_pct": round(e2e_far * 100.0, 2) if e2e_far is not None else None,
            "far": cond_far,
            "far_pct": round(cond_far * 100.0, 2) if cond_far is not None else None,
        }

    return {
        "UNRELATED_NO_LEAF": _cat_far({"UNRELATED_NO_LEAF"}),
        "MULTI_PLANT_SCENE": _cat_far({"MULTI_PLANT_SCENE"}),
        "UNSUPPORTED_CROP": _cat_far({"UNSUPPORTED_CROP"}),
        "combined_unsuitable_no_isolated_leaf": _cat_far({"UNRELATED_NO_LEAF", "MULTI_PLANT_SCENE"}),
        "combined_all_negative_categories": _cat_far({"UNRELATED_NO_LEAF", "MULTI_PLANT_SCENE", "UNSUPPORTED_CROP"}),
    }


def compute_frr_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    7.4: False Rejection Rate (FRR) across valid supported leaf categories.
    """
    def _cat_frr(cat_names: set) -> Dict[str, Any]:
        sub = [r for r in records if r.get("category") in cat_names]
        evaluated = [r for r in sub if _is_evaluated(r)]
        abstained = sum(1 for r in evaluated if r["prediction_status"] == "ABSTAIN")
        correct = sum(
            1 for r in evaluated
            if r["prediction_status"] == "PREDICTION_AVAILABLE"
            and r.get("true_class")
            and r["predicted_class"] == r["true_class"]
        )
        incorrect_accepted = sum(
            1 for r in evaluated
            if r["prediction_status"] == "PREDICTION_AVAILABLE"
            and r.get("true_class")
            and r["predicted_class"] != r["true_class"]
        )
        invalid_img = sum(1 for r in sub if r.get("prediction_status") == "INVALID_IMAGE")
        errors = sum(1 for r in sub if r.get("prediction_status") == "ERROR")
        cond_frr = round(abstained / len(evaluated), 4) if evaluated else None
        e2e_rej = round((abstained + invalid_img) / len(sub), 4) if sub else None
        return {
            "total_records": len(sub),
            "evaluated": len(evaluated),
            "correct_predictions": correct,
            "incorrect_predictions": incorrect_accepted,
            "abstentions": abstained,
            "invalid_image_rejected": invalid_img,
            "errors": errors,
            "conditional_frr": cond_frr,
            "conditional_frr_pct": round(cond_frr * 100.0, 2) if cond_frr is not None else None,
            "end_to_end_rejection_rate": e2e_rej,
            "end_to_end_rejection_rate_pct": round(e2e_rej * 100.0, 2) if e2e_rej is not None else None,
            "frr": cond_frr,
            "frr_pct": round(cond_frr * 100.0, 2) if cond_frr is not None else None,
        }

    return {
        "SUPPORTED_DISEASE_LEAF": _cat_frr({"SUPPORTED_DISEASE_LEAF"}),
        "HEALTHY_LEAF": _cat_frr({"HEALTHY_LEAF"}),
        "FIELD_COMPLEX_BACKGROUND": _cat_frr({"FIELD_COMPLEX_BACKGROUND"}),
        "combined_valid_supported_leaf": _cat_frr(VALID_LEAF_CATEGORIES),
    }


def compute_attribute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    8: Exploratory attribute-conditioned analysis.
    Evaluates each attribute ONLY on records where that attribute is known (True/False),
    preserving null as unknown.
    """
    results = {}
    for attr in VISUAL_ATTRIBUTES:
        attr_summary = {}
        for val_label, target_bool in [("true", True), ("false", False)]:
            sub = [
                r for r in records
                if r.get("visual_attributes", {}).get(attr) is target_bool
                and _is_evaluated(r)
            ]
            if not sub:
                attr_summary[val_label] = {"n": 0}
                continue

            accepted = sum(1 for r in sub if r["prediction_status"] == "PREDICTION_AVAILABLE")
            abstained = sum(1 for r in sub if r["prediction_status"] == "ABSTAIN")
            confs = [r["confidence"] for r in sub if r["confidence"] is not None]

            canon_sub = [r for r in sub if r.get("true_class")]
            canon_acc = (
                round(
                    sum(
                        1 for r in canon_sub
                        if r["prediction_status"] == "PREDICTION_AVAILABLE"
                        and r["predicted_class"] == r["true_class"]
                    ) / len(canon_sub),
                    4,
                )
                if canon_sub
                else None
            )

            attr_summary[val_label] = {
                "n": len(sub),
                "accepted": accepted,
                "abstained": abstained,
                "acceptance_rate": round(accepted / len(sub), 4),
                "abstention_rate": round(abstained / len(sub), 4),
                "mean_confidence": round(float(np.mean(confs)), 4) if confs else None,
                "n_canonical_labelled": len(canon_sub),
                "canonical_accuracy": canon_acc,
            }
        results[attr] = attr_summary
    return results


def compute_all_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute complete suite of baseline evaluation metrics for a split."""
    total_records = len(records)
    status_counts = dict(Counter(r.get("prediction_status") for r in records))
    times = [r["inference_time_ms"] for r in records if r.get("inference_time_ms") is not None]

    # Calibration (7.5): Valid labelled supported leaf samples
    cal_recs_all = [
        r for r in records
        if r.get("category") in VALID_LEAF_CATEGORIES
        and r.get("true_class")
        and _is_evaluated(r)
        and r.get("confidence") is not None
    ]
    ece_all = compute_ece(
        confidences=[r["confidence"] for r in cal_recs_all],
        correctness=[
            1 if (r.get("predicted_class") == r["true_class"]) else 0
            for r in cal_recs_all
        ],
    )

    cal_recs_accepted = [r for r in cal_recs_all if r["prediction_status"] == "PREDICTION_AVAILABLE"]
    ece_accepted = compute_ece(
        confidences=[r["confidence"] for r in cal_recs_accepted],
        correctness=[1 if r["predicted_class"] == r["true_class"] else 0 for r in cal_recs_accepted],
    )

    # OOD AUROC (7.6): Exposed MSP only; raw logits/energy/entropy not exposed
    pos_msp = [
        r["confidence"] for r in records
        if r.get("category") in VALID_LEAF_CATEGORIES
        and _is_evaluated(r)
        and r.get("confidence") is not None
    ]
    neg_unrelated_msp = [
        r["confidence"] for r in records
        if r.get("category") == "UNRELATED_NO_LEAF"
        and _is_evaluated(r)
        and r.get("confidence") is not None
    ]
    neg_all_unsuitable_msp = [
        r["confidence"] for r in records
        if r.get("category") in {"UNRELATED_NO_LEAF", "MULTI_PLANT_SCENE", "UNSUPPORTED_CROP"}
        and _is_evaluated(r)
        and r.get("confidence") is not None
    ]

    return {
        "overview": {
            "total_records": total_records,
            "status_counts": status_counts,
            "mean_inference_time_ms": round(float(np.mean(times)), 2) if times else None,
            "median_inference_time_ms": round(float(np.median(times)), 2) if times else None,
        },
        "classification": compute_classification_metrics(records),
        "crop_identification": compute_crop_metrics(records),
        "far": compute_far_metrics(records),
        "frr": compute_frr_metrics(records),
        "calibration": {
            "all_evaluated_valid_leaves": ece_all,
            "accepted_only_valid_leaves": ece_accepted,
        },
        "ood_auroc": {
            "ood_score_definition": "1 - Maximum Softmax Probability (OOD positive class; mathematically equivalent to MSP with valid leaves positive)",
            "msp_valid_vs_unrelated": compute_msp_ood_auroc(pos_msp, neg_unrelated_msp),
            "msp_valid_vs_all_negative": compute_msp_ood_auroc(pos_msp, neg_all_unsuitable_msp),
            "energy_ood_auroc": "NOT COMPUTABLE WITH CURRENT EXPOSED INTERFACE",
            "entropy_ood_auroc": "NOT COMPUTABLE WITH CURRENT EXPOSED INTERFACE",
            "reason": "CropDiseasePredictor.predict() exposes top-3 calibrated softmax probabilities (MSP) but does not expose raw logits or the full 38-class distribution.",
        },
        "attribute_analysis": compute_attribute_metrics(records),
    }
