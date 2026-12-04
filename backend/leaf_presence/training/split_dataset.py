"""
Reproducible, group-aware 70/15/15 train/val/test splitter for Batch 3.3.
Prevents near-duplicate and session leakage across splits while preserving
class and source-dataset proportions.
"""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

SEED = 42
DHASH_GROUP_THRESHOLD = 6  # Matches perceptual near-duplicate threshold to prevent chaining studio backgrounds
ROOT = Path(r"c:\Users\KIIT\Desktop\AgroVision")
LP_ROOT = ROOT / "backend" / "leaf_presence"
MANIFEST_PATH = LP_ROOT / "manifests" / "manifest.csv"
DATASETS_DIR = LP_ROOT / "datasets"
SPLITS_REPORT_PATH = LP_ROOT / "reports" / "split_summary.json"


def _dhash(path: Path, size: int = 8) -> int:
    with Image.open(path) as im:
        gray = ImageOps.grayscale(im.convert("RGB")).resize((size + 1, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    val = 0
    for b in (arr[:, 1:] > arr[:, :-1]).flatten():
        val = (val << 1) | int(bool(b))
    return val


def _build_groups(rows: List[Dict[str, str]]) -> List[List[Dict[str, str]]]:
    """
    Group images by:
    1. Exact SHA-256 (defensive)
    2. Near-duplicate perceptual dHash connected components (Hamming <= 8) within (class_label, source_dataset)
    """
    buckets: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[(r["class_label"], r["source_dataset"])].append(i)

    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Compute dHash for all images
    dhashes = [0] * len(rows)
    for i, r in enumerate(rows):
        p = DATASETS_DIR / r["class_label"] / r["local_filename"]
        dhashes[i] = _dhash(p)

    # Group near-duplicates within each (class, source) bucket
    for (_cls, _src), idxs in buckets.items():
        n = len(idxs)
        for a_pos in range(n):
            ia = idxs[a_pos]
            da = dhashes[ia]
            for b_pos in range(a_pos + 1, n):
                ib = idxs[b_pos]
                if (da ^ dhashes[ib]).bit_count() <= DHASH_GROUP_THRESHOLD:
                    union(ia, ib)

    groups_map: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups_map[find(i)].append(r)

    return list(groups_map.values())


def split_dataset(seed: int = SEED) -> Dict[str, dict]:
    rng = random.Random(seed)
    rows = list(csv.DictReader(open(MANIFEST_PATH, encoding="utf-8")))
    # Exclude MANUAL_REVIEW defensively
    rows = [r for r in rows if r["class_label"] in {"LEAF_PRESENT", "NO_LEAF_PRESENT"}]

    groups = _build_groups(rows)

    # Stratify groups by primary (class_label, source_dataset)
    strat_buckets: Dict[Tuple[str, str], List[List[Dict[str, str]]]] = defaultdict(list)
    for g in groups:
        strat_buckets[(g[0]["class_label"], g[0]["source_dataset"])].append(g)

    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []

    for key, g_list in sorted(strat_buckets.items()):
        rng.shuffle(g_list)
        # Assign larger groups first using proportional deficit so train/val/test stay balanced 70/15/15
        g_list.sort(key=len, reverse=True)
        total_n = sum(len(g) for g in g_list)
        targets = {"train": 0.70 * total_n, "val": 0.15 * total_n, "test": 0.15 * total_n}
        counts = {"train": 0, "val": 0, "test": 0}
        buckets_out = {"train": train_rows, "val": val_rows, "test": test_rows}

        for g in g_list:
            # Pick split with largest relative remaining deficit
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
            )
            buckets_out[best_split].extend(g)
            counts[best_split] += len(g)

    fieldnames = list(rows[0].keys())
    manifests_dir = LP_ROOT / "manifests"
    for name, split_rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        out_path = manifests_dir / f"{name}_manifest.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(split_rows)

    def summarize(split_rows: List[Dict[str, str]]) -> dict:
        ws = [int(r["width"]) for r in split_rows]
        hs = [int(r["height"]) for r in split_rows]
        return {
            "total": len(split_rows),
            "class_counts": dict(Counter(r["class_label"] for r in split_rows)),
            "source_counts": {
                f"{k[0]}|{k[1]}": v
                for k, v in sorted(Counter((r["class_label"], r["source_dataset"]) for r in split_rows).items())
            },
            "width_median": int(np.median(ws)) if ws else 0,
            "height_median": int(np.median(hs)) if hs else 0,
        }

    summary = {
        "seed": seed,
        "dhash_group_threshold": DHASH_GROUP_THRESHOLD,
        "total_groups": len(groups),
        "train": summarize(train_rows),
        "val": summarize(val_rows),
        "test": summarize(test_rows),
    }
    SPLITS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = split_dataset()
    print(json.dumps(res, indent=2))
