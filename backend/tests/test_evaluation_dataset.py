"""
Automated quality verification tests for the AgroVision Phase 2.5.1 evaluation dataset
and manifests under backend/ml_evaluation/.
"""

import csv
from pathlib import Path
from PIL import Image
import pytest

from backend.ml.class_mapping import CANONICAL_CLASSES

EVAL_ROOT = Path(__file__).resolve().parents[1] / "ml_evaluation"
MANIFESTS_DIR = EVAL_ROOT / "manifests"
DATASETS_DIR = EVAL_ROOT / "datasets"

ALLOWED_CATEGORIES = {
    "SUPPORTED_DISEASE_LEAF",
    "HEALTHY_LEAF",
    "FIELD_COMPLEX_BACKGROUND",
    "MULTI_PLANT_SCENE",
    "UNRELATED_NO_LEAF",
    "UNSUPPORTED_CROP",
}

REQUIRED_COLUMNS = {
    "image_id",
    "relative_image_path",
    "category",
    "ground_truth_crop",
    "ground_truth_disease",
    "canonical_class",
    "is_healthy",
    "is_supported_crop",
    "source_dataset",
    "license",
    "notes",
    "has_person",
    "has_animal",
    "has_complex_background",
    "has_multiple_plants",
    "has_multiple_leaves",
    "leaf_attached_to_plant",
    "leaf_isolated",
    "leaf_occluded",
    "is_leaf_visible",
    "width",
    "height",
    "sha256",
    "dedup_cluster_id",
}


def _load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def test_manifests_exist_and_have_required_columns():
    """Verify all three manifests and class_mapping.csv exist with expected schemas."""
    for name in [
        "complete_manifest.csv",
        "dev_calibration_manifest.csv",
        "held_out_eval_manifest.csv",
    ]:
        p = MANIFESTS_DIR / name
        assert p.exists(), f"Missing manifest: {p}"
        cols, rows = _load_csv(p)
        assert REQUIRED_COLUMNS.issubset(set(cols)), f"Missing columns in {name}"
        assert len(rows) > 0, f"Empty manifest: {name}"

    assert (MANIFESTS_DIR / "class_mapping.csv").exists()


def test_split_partition_and_zero_leakage():
    """Verify dev + held_out partition complete_manifest cleanly with zero duplicate cluster leakage."""
    _, complete = _load_csv(MANIFESTS_DIR / "complete_manifest.csv")
    _, dev = _load_csv(MANIFESTS_DIR / "dev_calibration_manifest.csv")
    _, held_out = _load_csv(MANIFESTS_DIR / "held_out_eval_manifest.csv")

    complete_ids = {r["image_id"] for r in complete}
    dev_ids = {r["image_id"] for r in dev}
    held_ids = {r["image_id"] for r in held_out}

    assert len(complete_ids) == len(complete), "Duplicate image_id found in complete_manifest.csv"
    assert dev_ids.isdisjoint(held_ids), "Image ID overlap between dev and held_out splits"
    assert dev_ids | held_ids == complete_ids, "Dev + held_out do not equal complete_manifest"

    # Verify zero exact SHA-256 or perceptual dedup_cluster_id overlap
    dev_shas = {r["sha256"] for r in dev}
    held_shas = {r["sha256"] for r in held_out}
    assert dev_shas.isdisjoint(held_shas), "Exact SHA-256 duplicate crossed splits"

    dev_clusters = {r["dedup_cluster_id"] for r in dev}
    held_clusters = {r["dedup_cluster_id"] for r in held_out}
    assert dev_clusters.isdisjoint(held_clusters), "Near-duplicate cluster crossed splits"


def test_annotation_integrity_and_canonical_mapping():
    """Verify category validity, canonical class matching, and null rules for unrelated/unsupported."""
    _, complete = _load_csv(MANIFESTS_DIR / "complete_manifest.csv")
    present_categories = set()

    for r in complete:
        cat = r["category"]
        assert cat in ALLOWED_CATEGORIES, f"Invalid category: {cat}"
        present_categories.add(cat)

        assert r["source_dataset"].strip() != "", f"Missing source_dataset for {r['image_id']}"
        assert r["license"].strip() != "", f"Missing license for {r['image_id']}"

        if r["canonical_class"]:
            assert r["canonical_class"] in CANONICAL_CLASSES, f"Unknown canonical_class: {r['canonical_class']}"
            assert r["is_supported_crop"] == "true"

        if cat == "UNSUPPORTED_CROP":
            assert r["is_supported_crop"] == "false"
            assert r["canonical_class"] == ""

        if cat == "UNRELATED_NO_LEAF":
            assert r["is_supported_crop"] == "false"
            assert r["ground_truth_crop"] == ""
            assert r["ground_truth_disease"] == ""
            assert r["canonical_class"] == ""

    assert present_categories == ALLOWED_CATEGORIES, "Not all 6 evaluation categories are populated"


def test_local_image_files_exist_and_open_cleanly():
    """Verify every relative_image_path resolves to a readable, non-corrupted image when datasets/ exists."""
    _, complete = _load_csv(MANIFESTS_DIR / "complete_manifest.csv")
    if not DATASETS_DIR.exists() or not (DATASETS_DIR / complete[0]["relative_image_path"]).exists():
        pytest.skip("Local gitignored evaluation images not present on disk.")

    for r in complete:
        img_path = DATASETS_DIR / r["relative_image_path"]
        assert img_path.exists(), f"Missing image file: {img_path}"
        with Image.open(img_path) as img:
            w, h = img.size
            assert w == int(r["width"]) and h == int(r["height"])
