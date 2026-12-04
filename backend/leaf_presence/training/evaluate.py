"""
Validation threshold selection, locked internal test evaluation, CPU latency benchmarking,
source-held-out diagnostic experiment, and observational external benchmark evaluation
for AgroVision Batch 3.3.
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.leaf_presence.training.dataset import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    LeafPresenceDataset,
    load_manifest_rows,
)
from backend.leaf_presence.training.train import build_model, train_architecture
from backend.leaf_presence.training.transforms import INPUT_SIZE, get_eval_transforms

ROOT = Path(r"c:\Users\KIIT\Desktop\AgroVision")
LP_ROOT = ROOT / "backend" / "leaf_presence"
DATASETS_DIR = LP_ROOT / "datasets"
MANIFESTS_DIR = LP_ROOT / "manifests"
MODELS_DIR = LP_ROOT / "models"
REPORTS_DIR = LP_ROOT / "reports"
EVAL_BENCH_DIR = ROOT / "backend" / "ml_evaluation"


@torch.no_grad()
def predict_rows(
    model: torch.nn.Module,
    rows: List[Dict[str, str]],
    datasets_dir: Path,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (probs_leaf_present, true_labels) for manifest rows."""
    ds = LeafPresenceDataset(rows, datasets_dir, transform=get_eval_transforms(INPUT_SIZE))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs_all: List[float] = []
    labels_all: List[int] = []
    model.eval()
    for x, y, _meta in loader:
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        probs_all.extend(probs.cpu().tolist())
        labels_all.extend(y.tolist())
    return np.asarray(probs_all, dtype=np.float64), np.asarray(labels_all, dtype=np.int64)


def compute_binary_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    n = len(labels)

    acc = (tp + tn) / max(n, 1)
    leaf_prec = tp / max(tp + fp, 1)
    leaf_rec = tp / max(tp + fn, 1)
    leaf_f1 = (2 * leaf_prec * leaf_rec) / max(leaf_prec + leaf_rec, 1e-12)

    noleaf_prec = tn / max(tn + fn, 1)
    noleaf_rec = tn / max(tn + fp, 1)
    noleaf_f1 = (2 * noleaf_prec * noleaf_rec) / max(noleaf_prec + noleaf_rec, 1e-12)

    macro_f1 = 0.5 * (leaf_f1 + noleaf_f1)
    far = fp / max(fp + tn, 1)
    frr = fn / max(fn + tp, 1)

    return {
        "threshold": round(float(threshold), 2),
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "leaf_present_precision": round(leaf_prec, 4),
        "leaf_present_recall": round(leaf_rec, 4),
        "leaf_present_f1": round(leaf_f1, 4),
        "no_leaf_present_precision": round(noleaf_prec, 4),
        "no_leaf_present_recall": round(noleaf_rec, 4),
        "no_leaf_present_f1": round(noleaf_f1, 4),
        "far": round(far, 4),
        "frr": round(frr, 4),
    }


def select_validation_threshold(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Sweep thresholds [0.10 .. 0.90] on validation data ONLY.
    Prioritize LEAF_PRESENT recall >= 0.97 (FRR <= 0.03) while maximizing macro_f1.
    """
    sweep = [compute_binary_metrics(probs, labels, t) for t in np.arange(0.10, 0.91, 0.05)]
    high_recall = [m for m in sweep if m["leaf_present_recall"] >= 0.97]
    pool = high_recall if high_recall else sweep
    best = max(pool, key=lambda m: (m["macro_f1"], -m["frr"], -m["far"]))
    return best["threshold"], sweep


def compute_source_breakdown(
    rows: List[Dict[str, str]],
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, Any]]:
    preds = (probs >= threshold).astype(np.int64)
    by_src: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[(r["class_label"], r["source_dataset"])].append(i)

    out: Dict[str, Dict[str, Any]] = {}
    for (cls_lbl, src), idxs in sorted(by_src.items()):
        idx_arr = np.asarray(idxs, dtype=np.int64)
        sub_y = labels[idx_arr]
        sub_p = preds[idx_arr]
        acc = float(np.mean(sub_y == sub_p))
        entry: Dict[str, Any] = {
            "class_label": cls_lbl,
            "source_dataset": src,
            "n": len(idxs),
            "correct": int(np.sum(sub_y == sub_p)),
            "accuracy": round(acc, 4),
        }
        if cls_lbl == "LEAF_PRESENT":
            entry["frr"] = round(1.0 - acc, 4)
        else:
            entry["far"] = round(1.0 - acc, 4)
        out[f"{cls_lbl}|{src}"] = entry
    return out


@torch.no_grad()
def benchmark_cpu_latency(model: torch.nn.Module, warmup: int = 20, runs: int = 200) -> Dict[str, float]:
    model.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    for _ in range(warmup):
        _ = model(dummy)
    times_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(dummy)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


@torch.no_grad()
def evaluate_external_benchmark_observational(
    model: torch.nn.Module,
    threshold: float,
) -> Dict[str, Any]:
    """
    Evaluate locked binary leaf-presence model on backend/ml_evaluation/ manifests
    strictly as an observational diagnostic grouped by the original 6 categories.
    """
    from PIL import Image

    tf = get_eval_transforms(INPUT_SIZE)
    model.eval()
    results: Dict[str, Any] = {}

    for split_name, man_name in [
        ("dev", "dev_calibration_manifest.csv"),
        ("held_out", "held_out_eval_manifest.csv"),
    ]:
        man_path = EVAL_BENCH_DIR / "manifests" / man_name
        rows = list(csv.DictReader(open(man_path, encoding="utf-8")))
        cat_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "leaf_present_pred": 0, "no_leaf_pred": 0, "errors": 0})
        for r in rows:
            cat = r["category"]
            cat_stats[cat]["total"] += 1
            img_path = EVAL_BENCH_DIR / "datasets" / r["relative_image_path"]
            try:
                with Image.open(img_path) as im:
                    x = tf(im.convert("RGB")).unsqueeze(0)
                prob_leaf = float(torch.softmax(model(x), dim=1)[0, 1].item())
                if prob_leaf >= threshold:
                    cat_stats[cat]["leaf_present_pred"] += 1
                else:
                    cat_stats[cat]["no_leaf_pred"] += 1
            except Exception:
                cat_stats[cat]["errors"] += 1

        formatted = {}
        for cat, st in sorted(cat_stats.items()):
            tot = max(st["total"] - st["errors"], 1)
            formatted[cat] = {
                **st,
                "leaf_present_rate": round(st["leaf_present_pred"] / tot, 4),
                "no_leaf_rate": round(st["no_leaf_pred"] / tot, 4),
            }
        results[split_name] = formatted
    return results


def run_source_held_out_diagnostic() -> Dict[str, Any]:
    """
    Diagnostic experiment: hold out PlantLeaves-Seg (Zenodo), DTD-NaturalTextures, and Caltech-101-Objects
    from training to measure cross-source generalization on completely unseen image domains.
    Saves diagnostic weights in scratch/ only.
    """
    held_sources = {
        "PlantLeaves-Seg (Zenodo 14707857)",
        "DTD-NaturalTextures",
        "Caltech-101-Objects",
    }
    train_rows = [
        r for r in load_manifest_rows(MANIFESTS_DIR / "train_manifest.csv")
        if r["source_dataset"] not in held_sources
    ]
    val_rows = [
        r for r in load_manifest_rows(MANIFESTS_DIR / "val_manifest.csv")
        if r["source_dataset"] not in held_sources
    ]
    diag_dir = Path(r"C:\Users\KIIT\.gemini\antigravity\brain\486f2ae4-2799-4ac6-bd2d-3e1283c4b580\scratch\diag_source_held_out")
    train_architecture(
        arch="mobilenetv3_small",
        stage1_epochs=1,
        stage2_epochs=4,
        batch_size=32,
        patience=2,
        train_rows_override=train_rows,
        val_rows_override=val_rows,
        out_dir_override=diag_dir,
    )
    model = build_model("mobilenetv3_small", pretrained=False)
    model.load_state_dict(torch.load(diag_dir / "model.pt", map_location="cpu", weights_only=True))

    all_rows = load_manifest_rows(MANIFESTS_DIR / "manifest.csv")
    unseen_rows = [r for r in all_rows if r["source_dataset"] in held_sources]
    probs, labels = predict_rows(model, unseen_rows, DATASETS_DIR)
    overall = compute_binary_metrics(probs, labels, 0.50)
    by_source = compute_source_breakdown(unseen_rows, probs, labels, 0.50)
    return {
        "held_out_sources": sorted(held_sources),
        "n_unseen": len(unseen_rows),
        "overall_at_050": overall,
        "by_source": by_source,
    }


def evaluate_all(run_external_diag: bool = True, run_source_diag: bool = True) -> Dict[str, Any]:
    val_rows = load_manifest_rows(MANIFESTS_DIR / "val_manifest.csv")
    test_rows = load_manifest_rows(MANIFESTS_DIR / "test_manifest.csv")

    summary: Dict[str, Any] = {"models": {}}
    for arch in ["mobilenetv3_small", "efficientnet_b0"]:
        model_dir = MODELS_DIR / arch
        ckpt_path = model_dir / "model.pt"
        artifact_path = model_dir / "artifact.json"
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))

        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

        # 1. Validation threshold sweep ONLY
        val_probs, val_labels = predict_rows(model, val_rows, DATASETS_DIR)
        best_thresh, sweep = select_validation_threshold(val_probs, val_labels)
        val_metrics = compute_binary_metrics(val_probs, val_labels, best_thresh)

        # Lock threshold into artifact.json
        artifact["selected_threshold"] = best_thresh
        artifact["validation_metrics"] = val_metrics

        # 2. Single-shot locked internal test evaluation
        test_probs, test_labels = predict_rows(model, test_rows, DATASETS_DIR)
        test_metrics = compute_binary_metrics(test_probs, test_labels, best_thresh)
        test_at_050 = compute_binary_metrics(test_probs, test_labels, 0.50)
        source_perf = compute_source_breakdown(test_rows, test_probs, test_labels, best_thresh)

        # 3. Model size & CPU latency
        model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
        latency = benchmark_cpu_latency(model)

        artifact["test_metrics"] = test_metrics
        artifact["test_source_breakdown"] = source_perf
        artifact["model_size_mb"] = model_size_mb
        artifact["cpu_latency_ms"] = latency
        artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

        model_res: Dict[str, Any] = {
            "artifact_path": str(artifact_path),
            "weights_path": str(ckpt_path),
            "selected_threshold": best_thresh,
            "val_sweep": sweep,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_metrics_at_050": test_at_050,
            "test_source_breakdown": source_perf,
            "model_size_mb": model_size_mb,
            "cpu_latency_ms": latency,
        }
        if run_external_diag:
            model_res["external_benchmark_observational"] = evaluate_external_benchmark_observational(
                model, best_thresh
            )
        summary["models"][arch] = model_res

    if run_source_diag:
        summary["source_held_out_diagnostic"] = run_source_held_out_diagnostic()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = evaluate_all()
    for arch, m in res["models"].items():
        tm = m["test_metrics"]
        print(
            f"\n=== {arch} (threshold={m['selected_threshold']}) ===\n"
            f"Test Acc={tm['accuracy']} | Macro-F1={tm['macro_f1']} | "
            f"Leaf Recall={tm['leaf_present_recall']} | NoLeaf Recall={tm['no_leaf_present_recall']} | "
            f"FAR={tm['far']} | FRR={tm['frr']} | Size={m['model_size_mb']} MB | "
            f"CPU Latency={m['cpu_latency_ms']['mean_ms']} ms (median {m['cpu_latency_ms']['median_ms']} ms)"
        )
