"""
Report and confusion matrix generation for AgroVision baseline evaluation.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image


def save_confusion_matrix_artifacts(
    cm_list: List[List[int]],
    labels: List[str],
    output_stem: Path,
) -> None:
    """
    Save confusion matrix as CSV and a crisp row-normalized PNG heatmap using Pillow
    (requires no matplotlib dependency).
    """
    if not cm_list or not labels:
        return

    output_stem.parent.mkdir(parents=True, exist_ok=True)

    # 1. Save machine-readable CSV
    csv_path = output_stem.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + labels)
        for lbl, row in zip(labels, cm_list):
            writer.writerow([lbl] + row)

    # 2. Render row-normalized heatmap PNG via Pillow
    cm = np.asarray(cm_list, dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums

    n = len(labels)
    cell = 20
    img_arr = np.full((n * cell, n * cell, 3), 255, dtype=np.uint8)
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            # Blue-scale shading: white (255,255,255) -> deep blue (20, 70, 170)
            r = int(255 - v * 235)
            g = int(255 - v * 185)
            b = int(255 - v * 85)
            img_arr[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = [r, g, b]

    png_path = output_stem.with_suffix(".png")
    Image.fromarray(img_arr, mode="RGB").save(png_path)


def format_split_markdown(split_name: str, summary: Dict[str, Any], is_held_out: bool = False) -> str:
    """Format a structured Markdown report for a single evaluation split."""
    ov = summary["overview"]
    cls_m = summary["classification"]
    crop_m = summary["crop_identification"]
    far = summary["far"]
    frr = summary["frr"]
    cal = summary["calibration"]["all_evaluated_valid_leaves"]
    ood = summary["ood_auroc"]
    attrs = summary["attribute_analysis"]

    title_label = "Held-Out Evaluation" if is_held_out else "Development / Calibration"
    lines = [
        f"# AgroVision — Baseline {title_label} Report (`{split_name}`)",
        "",
        "> **Note:** In-domain PlantVillage reported accuracy (`99.66%`) reflects controlled studio leaves only. "
        "Metrics below measure the **unmodified** MobileNetV2 model on external real-world, scene, unrelated, and unsupported-crop images.",
        "",
        "## 1. Execution Overview",
        f"- **Total Records:** `{ov['total_records']}`",
        f"- **Status Counts:** `{ov['status_counts']}`",
        f"- **Mean Inference Time:** `{ov['mean_inference_time_ms']} ms` | **Median:** `{ov['median_inference_time_ms']} ms`",
        "",
        "## 2. Supported Disease & Healthy Leaf Classification",
        f"- **Total Supported-Crop Records:** `{cls_m.get('total_supported_records', 0)}` (`{cls_m.get('supported_invalid_image_rejected', 0)}` `INVALID_IMAGE` rejected, `{cls_m.get('supported_evaluated', 0)}` evaluated)",
        f"- **Excluded Ambiguous Disease Labels (incl. in Crop Acc):** `{cls_m.get('excluded_ambiguous_disease', 0)}` (`Corn leaf blight`)",
        f"- **Valid Labelled Samples (Disease Denominator):** `{cls_m.get('n_valid_labelled', 0)}`",
        f"- **Correct:** `{cls_m.get('correct', 0)}` | **Incorrect (incl. abstained):** `{cls_m.get('incorrect', 0)}` | **Abstained:** `{cls_m.get('abstained', 0)}`",
        f"- **Accuracy:** `{cls_m.get('accuracy')}`",
        f"- **Macro Precision:** `{cls_m.get('macro_precision')}` | **Macro Recall:** `{cls_m.get('macro_recall')}` | **Macro F1:** `{cls_m.get('macro_f1')}`",
        "",
        "### Per-Crop Classification Accuracy (Canonical Labelled Samples)",
        "| Crop | Samples ($n$) | Correct | Accuracy |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for c_name, c_stats in cls_m.get("per_crop", {}).items():
        lines.append(f"| {c_name} | {c_stats['n']} | {c_stats['correct']} | {c_stats['accuracy']:.4f} |")

    lines.extend([
        "",
        "### Top Disease Misclassifications",
        "| True Class | Predicted Class | Count |",
        "| :--- | :--- | :---: |",
    ])
    for m in cls_m.get("top_misclassifications", []):
        lines.append(f"| `{m['true_class']}` | `{m['predicted_class']}` | {m['count']} |")

    lines.extend([
        "",
        "## 3. Crop Identification & Cross-Crop Errors",
        f"- **Supported-Crop Samples Evaluated:** `{crop_m.get('n', 0)}`",
        f"- **Crop Identification Accuracy:** `{crop_m.get('crop_accuracy')}` (`{crop_m.get('correct_crop', 0)}` / `{crop_m.get('n', 0)}`)",
        f"- **Wrong-Crop Accepted Predictions:** `{crop_m.get('wrong_crop_accepted', 0)}` (**Rate:** `{crop_m.get('wrong_crop_acceptance_rate')}`)",
        "",
        "### Top Cross-Crop Errors (Accepted Predictions)",
        "| True Crop | Predicted Crop | Count |",
        "| :--- | :--- | :---: |",
    ])
    for ce in crop_m.get("top_cross_crop_errors", []):
        lines.append(f"| {ce['true_crop']} | {ce['predicted_crop']} | {ce['count']} |")

    lines.extend([
        "",
        "## 4. False Acceptance Rate (FAR) — Unsuitable & Unsupported Inputs",
        "- `Conditional FAR = Accepted / Evaluated` | `End-to-End FAR = Accepted / Total` (counts `INVALID_IMAGE` as rejected).",
        "",
        "| Category | Total | Evaluated | Accepted | Abstained | Invalid Rejected | Conditional FAR (%) | End-to-End FAR (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k in ["UNRELATED_NO_LEAF", "MULTI_PLANT_SCENE", "UNSUPPORTED_CROP", "combined_unsuitable_no_isolated_leaf", "combined_all_negative_categories"]:
        s = far[k]
        lines.append(
            f"| `{k}` | {s['total_records']} | {s['evaluated']} | {s['accepted_predictions']} | {s['abstentions']} | {s['invalid_image_rejected']} | {s['conditional_far_pct']}% | {s['end_to_end_far_pct']}% |"
        )

    lines.extend([
        "",
        "## 5. False Rejection Rate (FRR) — Valid Supported Leaf Categories",
        "- `Conditional FRR = Abstained / Evaluated` | `End-to-End Rejection = (Abstained + Invalid Rejected) / Total`.",
        "",
        "| Category | Total | Evaluated | Correct | Incorrect | Abstained | Invalid Rejected | Conditional FRR (%) | End-to-End Rejection (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k in ["SUPPORTED_DISEASE_LEAF", "HEALTHY_LEAF", "FIELD_COMPLEX_BACKGROUND", "combined_valid_supported_leaf"]:
        s = frr[k]
        lines.append(
            f"| `{k}` | {s['total_records']} | {s['evaluated']} | {s['correct_predictions']} | {s['incorrect_predictions']} | {s['abstentions']} | {s['invalid_image_rejected']} | {s['conditional_frr_pct']}% | {s['end_to_end_rejection_rate_pct']}% |"
        )

    lines.extend([
        "",
        "## 6. Calibration (15 Equal-Width Bins) & OOD AUROC",
        "- **ECE Formula:** $\\sum_{b=1}^{15} \\frac{n_b}{N} |\\text{acc}(b) - \\text{conf}(b)|$ over `[0.0, 1/15]` and `(i/15, (i+1)/15]`; empty bins contribute `0`. Abstentions use their underlying top-1 class and confidence.",
        f"- **ECE (all evaluated valid leaves, $n={cal['n']}$):** `{cal['ece']}`",
        f"- **ECE (accepted-only selective calibration, $n={summary['calibration']['accepted_only_valid_leaves']['n']}$):** `{summary['calibration']['accepted_only_valid_leaves']['ece']}`",
        f"- **OOD Score Definition:** `OOD score = 1 - MSP` (OOD positive class; equivalent to MSP with valid leaves positive).",
        f"- **MSP OOD AUROC (Valid Leaf vs. Unrelated No-Leaf):** `{ood['msp_valid_vs_unrelated']}` *(near-random; MSP is not a reliable OOD detector)*",
        f"- **MSP OOD AUROC (Valid Leaf vs. All Negative Categories):** `{ood['msp_valid_vs_all_negative']}`",
        f"- **Energy / Entropy OOD AUROC:** `{ood['energy_ood_auroc']}` ({ood['reason']})",
        "",
        "## 7. Exploratory Attribute-Conditioned Analysis (Known Values Only)",
        "| Attribute | Value | $n$ | Acceptance Rate | Abstention Rate | Mean Conf | Canonical $n$ | Canonical Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for attr_name, val_dict in attrs.items():
        for val_lbl in ["true", "false"]:
            st = val_dict.get(val_lbl, {"n": 0})
            if st["n"] == 0:
                continue
            lines.append(
                f"| `{attr_name}` | `{val_lbl}` | {st['n']} | {st['acceptance_rate']} | {st['abstention_rate']} | {st['mean_confidence']} | {st['n_canonical_labelled']} | {st['canonical_accuracy']} |"
            )

    lines.extend([
        "",
        "## 8. Limitations",
        "- `Orange` has 0 external samples; `Wheat` has 10 samples (exploratory only).",
        "- Only `27` of `38` canonical classes are represented in PlantDoc; `Corn leaf blight` (`60` samples) is excluded from disease accuracy due to label ambiguity.",
        "- PlantDoc is internet-scraped and may contain occasional label noise.",
    ])

    return "\n".join(lines) + "\n"


def format_comparison_markdown(dev_summary: Dict[str, Any], held_summary: Dict[str, Any]) -> str:
    """Generate side-by-side comparison between Development and Held-Out baseline results."""
    def _g(d: Dict[str, Any], *keys):
        cur = d
        for k in keys:
            cur = cur.get(k, {}) if isinstance(cur, dict) else None
        return cur

    rows = [
        ("Evaluated Images (PREDICTION_AVAILABLE + ABSTAIN)",
         _g(dev_summary, "overview", "status_counts").get("PREDICTION_AVAILABLE", 0) + _g(dev_summary, "overview", "status_counts").get("ABSTAIN", 0),
         _g(held_summary, "overview", "status_counts").get("PREDICTION_AVAILABLE", 0) + _g(held_summary, "overview", "status_counts").get("ABSTAIN", 0)),
        ("Supported Leaf Accuracy", _g(dev_summary, "classification", "accuracy"), _g(held_summary, "classification", "accuracy")),
        ("Macro F1", _g(dev_summary, "classification", "macro_f1"), _g(held_summary, "classification", "macro_f1")),
        ("Crop Identification Accuracy", _g(dev_summary, "crop_identification", "crop_accuracy"), _g(held_summary, "crop_identification", "crop_accuracy")),
        ("Wrong-Crop Acceptance Rate", _g(dev_summary, "crop_identification", "wrong_crop_acceptance_rate"), _g(held_summary, "crop_identification", "wrong_crop_acceptance_rate")),
        ("Unrelated-Image Conditional FAR (%)", _g(dev_summary, "far", "UNRELATED_NO_LEAF", "conditional_far_pct"), _g(held_summary, "far", "UNRELATED_NO_LEAF", "conditional_far_pct")),
        ("Unrelated-Image End-to-End FAR (%)", _g(dev_summary, "far", "UNRELATED_NO_LEAF", "end_to_end_far_pct"), _g(held_summary, "far", "UNRELATED_NO_LEAF", "end_to_end_far_pct")),
        ("Multi-Plant Scene Conditional FAR (%)", _g(dev_summary, "far", "MULTI_PLANT_SCENE", "conditional_far_pct"), _g(held_summary, "far", "MULTI_PLANT_SCENE", "conditional_far_pct")),
        ("Multi-Plant Scene End-to-End FAR (%)", _g(dev_summary, "far", "MULTI_PLANT_SCENE", "end_to_end_far_pct"), _g(held_summary, "far", "MULTI_PLANT_SCENE", "end_to_end_far_pct")),
        ("Unsupported-Crop Conditional FAR (%)", _g(dev_summary, "far", "UNSUPPORTED_CROP", "conditional_far_pct"), _g(held_summary, "far", "UNSUPPORTED_CROP", "conditional_far_pct")),
        ("Unsupported-Crop End-to-End FAR (%)", _g(dev_summary, "far", "UNSUPPORTED_CROP", "end_to_end_far_pct"), _g(held_summary, "far", "UNSUPPORTED_CROP", "end_to_end_far_pct")),
        ("Supported-Leaf Conditional FRR (%)", _g(dev_summary, "frr", "combined_valid_supported_leaf", "conditional_frr_pct"), _g(held_summary, "frr", "combined_valid_supported_leaf", "conditional_frr_pct")),
        ("Supported-Leaf End-to-End Rejection (%)", _g(dev_summary, "frr", "combined_valid_supported_leaf", "end_to_end_rejection_rate_pct"), _g(held_summary, "frr", "combined_valid_supported_leaf", "end_to_end_rejection_rate_pct")),
        ("ECE (15 bins, all evaluated valid leaves)", _g(dev_summary, "calibration", "all_evaluated_valid_leaves", "ece"), _g(held_summary, "calibration", "all_evaluated_valid_leaves", "ece")),
        ("ECE (15 bins, accepted-only valid leaves)", _g(dev_summary, "calibration", "accepted_only_valid_leaves", "ece"), _g(held_summary, "calibration", "accepted_only_valid_leaves", "ece")),
        ("OOD AUROC (1 - MSP: Unrelated vs Valid)", _g(dev_summary, "ood_auroc", "msp_valid_vs_unrelated"), _g(held_summary, "ood_auroc", "msp_valid_vs_unrelated")),
    ]

    lines = [
        "# AgroVision — Baseline Development vs. Held-Out Comparison",
        "",
        "**In-Domain PlantVillage Reference (Original `metrics.json`):** Accuracy = `99.66%`, Macro-F1 = `99.52%`, ECE = `0.001836`.",
        "**External Curated Benchmark Results (Unmodified Model):**",
        "",
        "| Metric | Development (`dev`) | Held-Out (`held_out`) |",
        "| :--- | :---: | :---: |",
    ]
    for label, dv, hv in rows:
        lines.append(f"| {label} | `{dv}` | `{hv}` |")

    lines.extend([
        "",
        "## Key Observations",
        "- **Lab-to-Field Domain Gap:** Comparing external field accuracy against the `99.66%` PlantVillage test score quantifies the real-world domain shift.",
        "- **Closed-Set FAR:** High FAR on `UNRELATED_NO_LEAF`, `MULTI_PLANT_SCENE`, and `UNSUPPORTED_CROP` confirms that `softmax(logits / T)` with `0.30` threshold accepts non-leaf and unsupported inputs at high confidence.",
        "- **Cross-Crop Confusion:** Wrong-crop acceptance errors (such as Tomato $\\rightarrow$ Pepper/Potato) show the need for leaf localization and crop-aware filtering.",
    ])
    return "\n".join(lines) + "\n"


def generate_all_reports(
    reports_dir: Path,
    dev_summary: Dict[str, Any] = None,
    held_summary: Dict[str, Any] = None,
) -> None:
    """Write confusion matrix PNGs, Markdown reports, and combined baseline_summary.json."""
    cm_dir = reports_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    combined = {}
    if dev_summary is not None:
        combined["dev"] = dev_summary
        save_confusion_matrix_artifacts(
            dev_summary["classification"].get("confusion_matrix", []),
            dev_summary["classification"].get("confusion_matrix_labels", []),
            cm_dir / "dev_disease_confusion",
        )
        save_confusion_matrix_artifacts(
            dev_summary["crop_identification"].get("crop_confusion_matrix", []),
            dev_summary["crop_identification"].get("crop_confusion_labels", []),
            cm_dir / "dev_crop_confusion",
        )
        (reports_dir / "baseline_dev_report.md").write_text(
            format_split_markdown("dev", dev_summary, is_held_out=False), encoding="utf-8"
        )

    if held_summary is not None:
        combined["held_out"] = held_summary
        save_confusion_matrix_artifacts(
            held_summary["classification"].get("confusion_matrix", []),
            held_summary["classification"].get("confusion_matrix_labels", []),
            cm_dir / "held_out_disease_confusion",
        )
        save_confusion_matrix_artifacts(
            held_summary["crop_identification"].get("crop_confusion_matrix", []),
            held_summary["crop_identification"].get("crop_confusion_labels", []),
            cm_dir / "held_out_crop_confusion",
        )
        (reports_dir / "baseline_held_out_report.md").write_text(
            format_split_markdown("held_out", held_summary, is_held_out=True), encoding="utf-8"
        )

    if dev_summary is not None and held_summary is not None:
        (reports_dir / "baseline_comparison.md").write_text(
            format_comparison_markdown(dev_summary, held_summary), encoding="utf-8"
        )

    (reports_dir / "baseline_summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
