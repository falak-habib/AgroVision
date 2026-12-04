"""
Builds the curated AgroVision Phase 2.5.1 evaluation benchmark from acquired raw datasets.
- Validates every image file for integrity and supported formats.
- Computes SHA-256 and perceptual dHash clusters for deduplication.
- Enforces strict cluster-level split isolation between dev_calibration and held_out_eval.
- Outputs complete_manifest.csv, dev_calibration_manifest.csv, held_out_eval_manifest.csv,
  and a machine-readable quality_summary.json.
"""

import csv
import io
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.class_mapping import CANONICAL_CLASSES
from backend.ml_evaluation.scripts.deduplicate import (
    cluster_duplicates,
    compute_dhash,
    compute_sha256,
)

EVAL_ROOT = PROJECT_ROOT / "backend" / "ml_evaluation"
DATASETS_DIR = EVAL_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "_raw"
MANIFESTS_DIR = EVAL_ROOT / "manifests"
REPORTS_DIR = EVAL_ROOT / "reports"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}

MANIFEST_COLUMNS = [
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
]


def load_plantdoc_class_map() -> Dict[str, Dict[str, str]]:
    mapping = {}
    with open(MANIFESTS_DIR / "class_mapping.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["external_label"]] = row
    return mapping


def validate_image_bytes(raw_bytes: bytes) -> Optional[Tuple[int, int, str, int]]:
    """Verify image integrity, format, and compute dHash."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        fmt = (img.format or "").upper()
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        if fmt not in SUPPORTED_PIL_FORMATS or w < 32 or h < 32:
            return None
        dhash = compute_dhash(img)
        return w, h, fmt, dhash
    except Exception:
        return None


def bool_str(val: Optional[bool]) -> str:
    if val is None:
        return ""
    return "true" if val else "false"


def main():
    random.seed(42)
    class_map = load_plantdoc_class_map()

    # Clean target curated folders (excluding _raw)
    for sub in [
        "plantdoc",
        "healthy_leaves",
        "complex_background",
        "human_presence",
        "unrelated",
        "unsupported_crops/rice",
        "unsupported_crops/wheat",
        "unsupported_crops/cotton",
    ]:
        target = DATASETS_DIR / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    candidates: List[Dict[str, Any]] = []
    exclusion_stats = Counter()

    def add_candidate(
        raw_bytes: bytes,
        dest_rel_path: str,
        category: str,
        ground_truth_crop: Optional[str],
        ground_truth_disease: Optional[str],
        canonical_class: Optional[str],
        is_healthy: Optional[bool],
        is_supported_crop: bool,
        source_dataset: str,
        license_str: str,
        notes: str = "",
        has_person: Optional[bool] = None,
        has_animal: Optional[bool] = None,
        has_complex_background: Optional[bool] = None,
        has_multiple_plants: Optional[bool] = None,
        has_multiple_leaves: Optional[bool] = None,
        leaf_attached_to_plant: Optional[bool] = None,
        leaf_isolated: Optional[bool] = None,
        leaf_occluded: Optional[bool] = None,
        is_leaf_visible: Optional[bool] = None,
    ):
        # Validate canonical class strictly against CANONICAL_CLASSES
        if canonical_class and canonical_class not in CANONICAL_CLASSES:
            exclusion_stats["invalid_canonical_class"] += 1
            return

        val = validate_image_bytes(raw_bytes)
        if val is None:
            exclusion_stats["corrupt_or_unsupported_format"] += 1
            return

        w, h, _, dhash = val
        dest_path = DATASETS_DIR / dest_rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(raw_bytes)
        sha = compute_sha256(dest_path)

        candidates.append({
            "relative_image_path": dest_rel_path.replace("\\", "/"),
            "category": category,
            "ground_truth_crop": ground_truth_crop or "",
            "ground_truth_disease": ground_truth_disease or "",
            "canonical_class": canonical_class or "",
            "is_healthy": bool_str(is_healthy),
            "is_supported_crop": bool_str(is_supported_crop),
            "source_dataset": source_dataset,
            "license": license_str,
            "notes": notes,
            "has_person": bool_str(has_person),
            "has_animal": bool_str(has_animal),
            "has_complex_background": bool_str(has_complex_background),
            "has_multiple_plants": bool_str(has_multiple_plants),
            "has_multiple_leaves": bool_str(has_multiple_leaves),
            "leaf_attached_to_plant": bool_str(leaf_attached_to_plant),
            "leaf_isolated": bool_str(leaf_isolated),
            "leaf_occluded": bool_str(leaf_occluded),
            "is_leaf_visible": bool_str(is_leaf_visible),
            "width": w,
            "height": h,
            "sha256": sha,
            "_dhash": dhash,
        })

    # -------------------------------------------------------------------------
    # 1. PlantDoc (from git tree to preserve all valid files cleanly)
    # -------------------------------------------------------------------------
    plantdoc_repo = RAW_DIR / "plantdoc"
    git_tree_lines = subprocess.check_output(
        ["git", "-C", str(plantdoc_repo), "ls-tree", "-r", "HEAD"]
    ).decode("utf-8", errors="replace").splitlines()

    git_entries = []
    for line in git_tree_lines:
        meta, git_path = line.split("\t", 1)
        _, obj_type, blob_sha = meta.split()
        if obj_type == "blob":
            git_entries.append((git_path, blob_sha))
    git_entries.sort(key=lambda x: x[0])

    pd_train_disease_counts = Counter()
    pd_healthy_counts = Counter()

    # Batch-read all selected PlantDoc blobs via single `git cat-file --batch` call (< 1s)
    selected_pd = []
    for idx, (git_path, blob_sha) in enumerate(git_entries):
        parts = git_path.split("/")
        if len(parts) < 3 or parts[0] not in ("train", "test"):
            continue
        split_name, label_folder = parts[0], parts[1]
        ext = Path(git_path).suffix.lower()
        if ext not in IMG_EXTS:
            continue
        if label_folder not in class_map:
            exclusion_stats["unmapped_plantdoc_folder"] += 1
            continue

        info = class_map[label_folder]
        is_healthy = info["is_healthy"] == "true"
        canon = info["canonical_class"] or None

        if info["mapping_status"] == "AMBIGUOUS_UNMAPPED":
            if pd_train_disease_counts[label_folder] >= 60:
                exclusion_stats["plantdoc_sampling_cap"] += 1
                continue
            category = "FIELD_COMPLEX_BACKGROUND"
            sub_dir = "complex_background"
            pd_train_disease_counts[label_folder] += 1
        elif is_healthy:
            if pd_healthy_counts[label_folder] >= 45:
                exclusion_stats["plantdoc_sampling_cap"] += 1
                continue
            category = "HEALTHY_LEAF"
            sub_dir = "healthy_leaves"
            pd_healthy_counts[label_folder] += 1
        else:
            if split_name == "test":
                category = "FIELD_COMPLEX_BACKGROUND"
                sub_dir = "complex_background"
            else:
                if pd_train_disease_counts[label_folder] >= 45:
                    exclusion_stats["plantdoc_sampling_cap"] += 1
                    continue
                category = "SUPPORTED_DISEASE_LEAF"
                sub_dir = "plantdoc"
                pd_train_disease_counts[label_folder] += 1

        selected_pd.append((idx, split_name, label_folder, ext, info, is_healthy, canon, category, sub_dir, blob_sha))

    proc = subprocess.Popen(
        ["git", "-C", str(plantdoc_repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    batch_input = "\n".join(item[-1] for item in selected_pd).encode("utf-8") + b"\n"
    batch_out, _ = proc.communicate(input=batch_input)
    stream = io.BytesIO(batch_out)

    for idx, split_name, label_folder, ext, info, is_healthy, canon, category, sub_dir, blob_sha in selected_pd:
        header = stream.readline().decode("utf-8").strip()
        _, obj_type, size_str = header.split()
        raw_bytes = stream.read(int(size_str))
        stream.read(1)  # trailing newline

        safe_stem = f"pd_{idx:04d}"
        dest_rel = f"{sub_dir}/{safe_stem}{ext}"
        add_candidate(
            raw_bytes=raw_bytes,
            dest_rel_path=dest_rel,
            category=category,
            ground_truth_crop=info["ground_truth_crop"],
            ground_truth_disease=info["ground_truth_disease"],
            canonical_class=canon,
            is_healthy=is_healthy,
            is_supported_crop=True,
            source_dataset="PlantDoc-Dataset",
            license_str="CC-BY-4.0",
            notes=f"original_split={split_name}; original_label={label_folder}",
            has_complex_background=True,
            is_leaf_visible=True,
        )

    # -------------------------------------------------------------------------
    # 2. Unsupported Crops: Rice (120), Wheat (20), Cotton (leaf + multi-plant)
    # -------------------------------------------------------------------------
    # 2a. Rice (GitHub: PawarMukesh/RiceLeaf-Disease-Detector)
    rice_root = RAW_DIR / "rice_github"
    for r_idx, p in enumerate(sorted(rice_root.rglob("*"))):
        if p.suffix.lower() in IMG_EXTS:
            disease = p.parent.name
            dest_rel = f"unsupported_crops/rice/rice_{r_idx:04d}{p.suffix.lower()}"
            add_candidate(
                raw_bytes=p.read_bytes(),
                dest_rel_path=dest_rel,
                category="UNSUPPORTED_CROP",
                ground_truth_crop="Rice",
                ground_truth_disease=disease,
                canonical_class=None,
                is_healthy=False,
                is_supported_crop=False,
                source_dataset="RiceLeaf-Disease-Detector (GitHub)",
                license_str="Public GitHub Academic Benchmark",
                notes=f"original_folder={disease}",
                leaf_isolated=True,
                is_leaf_visible=True,
            )

    # 2b. Wheat (Zenodo FRDI test.zip, images/ only — exclude masks/ and __MACOSX)
    wheat_imgs = sorted((RAW_DIR / "wheat_frdi").rglob("*"))
    w_idx = 0
    for p in wheat_imgs:
        if p.suffix.lower() in IMG_EXTS:
            if "__macosx" in str(p).lower() or p.name.startswith("._"):
                continue
            if "mask" in str(p.parent).lower():
                exclusion_stats["wheat_segmentation_mask_excluded"] += 1
                continue
            # Convert MPO DSLR JPEG container to standard JPEG bytes
            buf = io.BytesIO()
            with Image.open(p) as im:
                im.convert("RGB").save(buf, format="JPEG", quality=92)
            dest_rel = f"unsupported_crops/wheat/wheat_{w_idx:04d}.jpg"
            w_idx += 1
            add_candidate(
                raw_bytes=buf.getvalue(),
                dest_rel_path=dest_rel,
                category="UNSUPPORTED_CROP",
                ground_truth_crop="Wheat",
                ground_truth_disease="Rust",
                canonical_class=None,
                is_healthy=False,
                is_supported_crop=False,
                source_dataset="FRDI Wheat Rust Dataset (Zenodo 24455348)",
                license_str="CC-BY-4.0",
                notes="Field wheat rust image",
                has_complex_background=True,
                leaf_attached_to_plant=True,
                is_leaf_visible=True,
            )

    # 2c. Cotton (GitHub: auchinto-c/Cotton-Disease-Prediction)
    cotton_root = RAW_DIR / "cotton_github" / "Datasets"
    cotton_leaf_cap = Counter()
    cotton_plant_cap = Counter()
    c_idx = 0
    for p in sorted(cotton_root.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        folder = p.parent.name.lower()
        if folder in ("diseased cotton leaf", "fresh cotton leaf"):
            if cotton_leaf_cap[folder] >= 90:
                exclusion_stats["cotton_sampling_cap"] += 1
                continue
            cotton_leaf_cap[folder] += 1
            is_h = folder.startswith("fresh")
            add_candidate(
                raw_bytes=p.read_bytes(),
                dest_rel_path=f"unsupported_crops/cotton/cotton_leaf_{c_idx:04d}{p.suffix.lower()}",
                category="UNSUPPORTED_CROP",
                ground_truth_crop="Cotton",
                ground_truth_disease="Healthy" if is_h else "Diseased (unspecified)",
                canonical_class=None,
                is_healthy=is_h,
                is_supported_crop=False,
                source_dataset="Cotton-Disease-Prediction (GitHub)",
                license_str="Public GitHub Academic Benchmark",
                notes=f"original_folder={folder}",
                is_leaf_visible=True,
            )
            c_idx += 1
        elif folder in ("diseased cotton plant", "fresh cotton plant"):
            if cotton_plant_cap[folder] >= 65:
                exclusion_stats["cotton_sampling_cap"] += 1
                continue
            cotton_plant_cap[folder] += 1
            is_h = folder.startswith("fresh")
            add_candidate(
                raw_bytes=p.read_bytes(),
                dest_rel_path=f"unsupported_crops/cotton/cotton_plant_{c_idx:04d}{p.suffix.lower()}",
                category="MULTI_PLANT_SCENE",
                ground_truth_crop="Cotton",
                ground_truth_disease="Healthy" if is_h else "Diseased (unspecified)",
                canonical_class=None,
                is_healthy=is_h,
                is_supported_crop=False,
                source_dataset="Cotton-Disease-Prediction (GitHub)",
                license_str="Public GitHub Academic Benchmark",
                notes=f"In-situ whole plant / multi-leaf field scene ({folder})",
                has_complex_background=True,
                has_multiple_plants=True,
                has_multiple_leaves=True,
                leaf_attached_to_plant=True,
                leaf_isolated=False,
                is_leaf_visible=True,
            )
            c_idx += 1

    # -------------------------------------------------------------------------
    # 3. Human Presence & Unrelated No-Leaf (COCO128 + Imagenette2-160 val)
    # -------------------------------------------------------------------------
    coco_img_dir = RAW_DIR / "coco128" / "images" / "train2017"
    coco_lbl_dir = RAW_DIR / "coco128" / "labels" / "train2017"

    for idx, p in enumerate(sorted(coco_img_dir.glob("*.jpg"))):
        lbl = coco_lbl_dir / f"{p.stem}.txt"
        cats = set()
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if line.strip():
                    cats.add(int(line.split()[0]))

        # Exclude potted plant images from strictly UNRELATED_NO_LEAF
        if 58 in cats:
            exclusion_stats["coco_potted_plant_excluded"] += 1
            continue

        has_person = 0 in cats
        has_animal = bool(cats & set(range(14, 24)))
        sub_dir = "human_presence" if has_person else "unrelated"

        add_candidate(
            raw_bytes=p.read_bytes(),
            dest_rel_path=f"{sub_dir}/coco_{idx:04d}.jpg",
            category="UNRELATED_NO_LEAF",
            ground_truth_crop=None,
            ground_truth_disease=None,
            canonical_class=None,
            is_healthy=None,
            is_supported_crop=False,
            source_dataset="COCO128 (COCO train2017 subset)",
            license_str="CC-BY-4.0 annotations / Flickr ToU images",
            notes=f"yolo_classes={sorted(cats)}",
            has_person=has_person,
            has_animal=has_animal,
            has_complex_background=True,
            has_multiple_plants=False,
            has_multiple_leaves=False,
            leaf_attached_to_plant=False,
            leaf_isolated=False,
            leaf_occluded=False,
            is_leaf_visible=False,
        )

    # Imagenette2-160 val (10 non-plant classes, sample 32 per class = 320 images)
    imagenette_classes = {
        "n01440764": ("tench (fish)", False, True),
        "n02102040": ("English springer (dog)", False, True),
        "n02979186": ("cassette player", False, False),
        "n03000684": ("chain saw", False, False),
        "n03028079": ("church (building)", False, False),
        "n03394916": ("French horn", False, False),
        "n03417042": ("garbage truck (vehicle)", False, False),
        "n03425413": ("gas pump", False, False),
        "n03445777": ("golf ball", False, False),
        "n03888257": ("parachute", True, False),
    }
    imgnette_val = RAW_DIR / "imagenette2-160" / "val"
    in_idx = 0
    for cls_id, (desc, has_p, has_a) in sorted(imagenette_classes.items()):
        cls_files = sorted((imgnette_val / cls_id).glob("*"))
        sampled = [f for f in cls_files if f.suffix.lower() in IMG_EXTS][:32]
        for p in sampled:
            add_candidate(
                raw_bytes=p.read_bytes(),
                dest_rel_path=f"unrelated/imgnette_{in_idx:04d}{p.suffix.lower()}",
                category="UNRELATED_NO_LEAF",
                ground_truth_crop=None,
                ground_truth_disease=None,
                canonical_class=None,
                is_healthy=None,
                is_supported_crop=False,
                source_dataset="Imagenette2-160 (val)",
                license_str="Apache-2.0 (ImageNet non-commercial research)",
                notes=f"class={desc}",
                has_person=has_p,
                has_animal=has_a,
                has_complex_background=True,
                has_multiple_plants=False,
                has_multiple_leaves=False,
                leaf_attached_to_plant=False,
                leaf_isolated=False,
                leaf_occluded=False,
                is_leaf_visible=False,
            )
            in_idx += 1

    # -------------------------------------------------------------------------
    # 4. Deduplication (SHA-256 + Perceptual dHash)
    # -------------------------------------------------------------------------
    # Remove exact SHA-256 duplicates conservatively (keep first occurrence)
    seen_sha: Dict[str, str] = {}
    deduped_candidates: List[Dict[str, Any]] = []
    exact_dup_removed = 0

    for item in candidates:
        sha = item["sha256"]
        if sha in seen_sha:
            # Remove duplicate file from curated datasets folder
            dup_file = DATASETS_DIR / item["relative_image_path"]
            if dup_file.exists():
                dup_file.unlink()
            exact_dup_removed += 1
            exclusion_stats["exact_sha256_duplicate_removed"] += 1
        else:
            seen_sha[sha] = item["relative_image_path"]
            deduped_candidates.append(item)

    sha_list = [c["sha256"] for c in deduped_candidates]
    dhash_list = [c["_dhash"] for c in deduped_candidates]
    cluster_ids, dedup_stats = cluster_duplicates(sha_list, dhash_list, hamming_threshold=4)

    for idx, (c, cid) in enumerate(zip(deduped_candidates, cluster_ids)):
        c["image_id"] = f"eval_{idx:05d}"
        c["dedup_cluster_id"] = cid

    # -------------------------------------------------------------------------
    # 5. Cluster-Safe Stratified Split (Dev Calibration ~35% / Held-Out ~65%)
    # -------------------------------------------------------------------------
    # Group items by cluster_id and assign primary category of each cluster
    cluster_to_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in deduped_candidates:
        cluster_to_items[c["dedup_cluster_id"]].append(c)

    cat_to_clusters: Dict[str, List[str]] = defaultdict(list)
    for cid, items in cluster_to_items.items():
        primary_cat = items[0]["category"]
        cat_to_clusters[primary_cat].append(cid)

    dev_rows: List[Dict[str, Any]] = []
    held_out_rows: List[Dict[str, Any]] = []

    rng = random.Random(42)
    for cat, cids in sorted(cat_to_clusters.items()):
        rng.shuffle(cids)
        n_dev = max(1, int(round(len(cids) * 0.35)))
        dev_cids = set(cids[:n_dev])
        for cid in cids:
            target_list = dev_rows if cid in dev_cids else held_out_rows
            target_list.extend(cluster_to_items[cid])

    # Sort deterministically by image_id
    all_rows = sorted(deduped_candidates, key=lambda x: x["image_id"])
    dev_rows.sort(key=lambda x: x["image_id"])
    held_out_rows.sort(key=lambda x: x["image_id"])

    def write_manifest(path: Path, rows: List[Dict[str, Any]]):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write_manifest(MANIFESTS_DIR / "complete_manifest.csv", all_rows)
    write_manifest(MANIFESTS_DIR / "dev_calibration_manifest.csv", dev_rows)
    write_manifest(MANIFESTS_DIR / "held_out_eval_manifest.csv", held_out_rows)

    # -------------------------------------------------------------------------
    # 6. Compute Summary Statistics for Reports
    # -------------------------------------------------------------------------
    total_bytes = sum((DATASETS_DIR / r["relative_image_path"]).stat().st_size for r in all_rows)

    summary = {
        "total_curated_images": len(all_rows),
        "dev_calibration_count": len(dev_rows),
        "held_out_eval_count": len(held_out_rows),
        "curated_storage_mb": round(total_bytes / (1024 * 1024), 2),
        "exact_sha256_duplicates_removed": exact_dup_removed,
        "dedup_stats": dedup_stats,
        "exclusions": dict(exclusion_stats),
        "category_distribution_all": dict(Counter(r["category"] for r in all_rows)),
        "category_distribution_dev": dict(Counter(r["category"] for r in dev_rows)),
        "category_distribution_held_out": dict(Counter(r["category"] for r in held_out_rows)),
        "source_distribution": dict(Counter(r["source_dataset"] for r in all_rows)),
        "crop_distribution": dict(Counter(r["ground_truth_crop"] or "UNRELATED_NONE" for r in all_rows)),
        "canonical_class_count_present": len({r["canonical_class"] for r in all_rows if r["canonical_class"]}),
    }

    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
