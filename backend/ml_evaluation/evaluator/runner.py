"""
Standalone Baseline Evaluation Runner.
Loads a manifest CSV, executes incremental CPU inference via BaselineInferenceAdapter,
saves per-image results (CSV + JSONL), and computes summary metrics.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.ml_evaluation.evaluator.inference import BaselineInferenceAdapter
from backend.ml_evaluation.evaluator.metrics import VISUAL_ATTRIBUTES, compute_all_metrics

logger = logging.getLogger("agrovision.evaluation")

REQUIRED_MANIFEST_COLUMNS = {
    "image_id",
    "relative_image_path",
    "category",
    "ground_truth_crop",
    "ground_truth_disease",
    "canonical_class",
    "is_healthy",
    "is_supported_crop",
    "source_dataset",
}

RESULT_CSV_COLUMNS = [
    "image_id",
    "image_path",
    "source_dataset",
    "split",
    "category",
    "true_crop",
    "true_class",
    "is_supported_crop",
    "predicted_crop",
    "predicted_disease",
    "predicted_class",
    "class_index",
    "confidence",
    "prediction_status",
    "top_candidates",
    "inference_time_ms",
    "error",
    "visual_attributes",
]


def parse_nullable_bool(val: Optional[str]) -> Optional[bool]:
    """Parse 'true'/'false'/'' strictly, preserving unknown ('') as None."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def load_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    """Load and validate manifest CSV columns."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Manifest CSV is empty or missing headers: {manifest_path}")
        missing_cols = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"Manifest missing required columns {missing_cols}: {manifest_path}")
        return list(reader)


def evaluate_split(
    split_name: str,
    manifest_path: Path,
    datasets_dir: Path,
    output_dir: Path,
    adapter: BaselineInferenceAdapter,
    progress_interval: int = 200,
) -> Dict[str, Any]:
    """
    Evaluate all images in a manifest incrementally on CPU and persist structured results.
    """
    rows = load_manifest(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    total = len(rows)
    logger.info("Starting baseline evaluation for split='%s' (%d images)", split_name, total)

    for idx, row in enumerate(rows, start=1):
        rel_path = row["relative_image_path"]
        img_path = datasets_dir / rel_path
        pred = adapter.evaluate_image(img_path)

        vis_attrs = {
            attr: parse_nullable_bool(row.get(attr))
            for attr in VISUAL_ATTRIBUTES
        }

        record = {
            "image_id": row["image_id"],
            "image_path": rel_path,
            "source_dataset": row["source_dataset"],
            "split": split_name,
            "category": row["category"],
            "true_crop": row["ground_truth_crop"] or None,
            "true_class": row["canonical_class"] or None,
            "is_supported_crop": parse_nullable_bool(row.get("is_supported_crop")),
            "predicted_crop": pred["predicted_crop"],
            "predicted_disease": pred["predicted_disease"],
            "predicted_class": pred["predicted_class"],
            "class_index": pred["class_index"],
            "confidence": pred["confidence"],
            "prediction_status": pred["prediction_status"],
            "top_candidates": pred["top_candidates"],
            "inference_time_ms": pred["inference_time_ms"],
            "error": pred["error"],
            "visual_attributes": vis_attrs,
        }
        records.append(record)

        if idx % progress_interval == 0 or idx == total:
            logger.info("[%s] Evaluated %d / %d images", split_name, idx, total)

    # Save per_image_results.jsonl
    jsonl_path = output_dir / "per_image_results.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Save per_image_results.csv
    csv_path = output_dir / "per_image_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            csv_row = dict(rec)
            csv_row["top_candidates"] = json.dumps(rec["top_candidates"])
            csv_row["visual_attributes"] = json.dumps(rec["visual_attributes"])
            writer.writerow(csv_row)

    summary = compute_all_metrics(records)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("[%s] Saved results and summary to %s", split_name, output_dir)

    return summary
