# AgroVision — ML Evaluation Benchmark & Baseline Runner (`backend/ml_evaluation/`)

A curated, deduplicated, and reproducible evaluation system for measuring the real-world reliability of AgroVision's **unmodified** PyTorch MobileNetV2 crop disease classifier across field conditions, healthy leaves, complex backgrounds, human-presence scenes, unrelated photographs, and unsupported crops.

> **Component Separation:** This benchmark and baseline runner evaluate the **original 38-class MobileNetV2 crop disease classifier** (`CropDiseasePredictor`). The upcoming **binary leaf-presence classifier** (`LEAF_PRESENT` vs. `NO_LEAF_PRESENT`, see [ML_RELIABILITY_IMPROVEMENT_ROADMAP.md](../../ML_RELIABILITY_IMPROVEMENT_ROADMAP.md)) is a separate component with a separate training dataset; this benchmark remains evaluation-only.

### Conceptual Mapping for Future Binary Leaf-Presence Evaluation
When evaluating the separate leaf-presence classifier on this benchmark (never for training or `held_out` model selection), the conceptual mapping is:
- `SUPPORTED_DISEASE_LEAF`, `HEALTHY_LEAF`, `FIELD_COMPLEX_BACKGROUND` $\rightarrow$ `LEAF_PRESENT` (verify image content)
- `MULTI_PLANT_SCENE`, `UNSUPPORTED_CROP` $\rightarrow$ `LEAF_PRESENT`, **if leaves are visible** (verify image content; preserve ambiguous examples for manual review)
- `UNRELATED_NO_LEAF` $\rightarrow$ `NO_LEAF_PRESENT` (verify no incidental leaves)

Original manifests remain unchanged.

---

## 1. Directory Structure

```text
backend/ml_evaluation/
├── README.md                          # Benchmark & evaluator documentation (this file)
├── evaluator/                         # Modular baseline evaluation package
│   ├── __init__.py
│   ├── inference.py                   # Adapter reusing backend.ml.CropDiseasePredictor
│   ├── metrics.py                     # Classification, crop ID, FAR, FRR, & attribute metrics
│   ├── calibration.py                 # 15-bin ECE & exposed MSP OOD AUROC
│   ├── reporting.py                   # Confusion matrix CSV/PNG & Markdown report generator
│   └── runner.py                      # Incremental split evaluator & CSV/JSONL serializer
├── scripts/
│   ├── deduplicate.py                 # SHA-256 + perceptual dHash clustering
│   ├── build_benchmark.py             # Curated dataset builder & cluster-safe splitter
│   └── run_baseline.py                # CLI entrypoint for baseline evaluation
├── manifests/                         # Versioned CSV manifests (tracked in Git)
│   ├── complete_manifest.csv          # Complete deduplicated benchmark (2,237 images)
│   ├── dev_calibration_manifest.csv   # Development / calibration split (786 images)
│   ├── held_out_eval_manifest.csv     # Strictly locked held-out split (1,451 images)
│   └── class_mapping.csv              # Explicit PlantDoc -> 38-class canonical mapping
├── datasets/                          # GITIGNORED — local curated benchmark images
├── results/                           # Per-image CSV/JSONL & summary.json outputs
│   ├── dev/
│   └── held_out/
├── reports/                           # Audit, quality, & baseline Markdown/JSON reports
│   └── confusion_matrices/
└── tests/
    └── test_evaluator.py              # Unit tests for evaluator & metrics
```

---

## 2. Running the Baseline Evaluation (PowerShell)

Run all commands from the repository root (`C:\Users\KIIT\Desktop\AgroVision`) using the project's backend virtual environment (`backend/.venv/Scripts/python.exe`), which already includes `torch`, `torchvision`, `numpy`, and `Pillow` (no extra dependencies required):

### Evaluate Development Split Only:
```powershell
.\backend\.venv\Scripts\python.exe -m backend.ml_evaluation.scripts.run_baseline --split dev
```

### Evaluate Held-Out Split Only:
```powershell
.\backend\.venv\Scripts\python.exe -m backend.ml_evaluation.scripts.run_baseline --split held_out
```

### Evaluate Both Splits & Generate Comparison Report:
```powershell
.\backend\.venv\Scripts\python.exe -m backend.ml_evaluation.scripts.run_baseline --split all
```

### Run Evaluator Unit Tests:
```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend/ml_evaluation/tests -v
```

---

## 3. Output Locations

- **Per-Image Predictions:** `results/{dev|held_out}/per_image_results.csv` and `per_image_results.jsonl`
- **Split Metrics JSON:** `results/{dev|held_out}/summary.json`
- **Reports:** `reports/pre_evaluation_audit.md`, `reports/baseline_dev_report.md`, `reports/baseline_held_out_report.md`, `reports/baseline_comparison.md`, and `reports/baseline_summary.json`
- **Confusion Matrices:** `reports/confusion_matrices/{dev|held_out}_{disease|crop}_confusion.{csv|png}`

---

## 4. Metric Definitions & Methodological Rules

1. **Supported Disease & Healthy Leaf Accuracy / Macro-F1:** Computed on `SUPPORTED_DISEASE_LEAF`, `HEALTHY_LEAF`, and `FIELD_COMPLEX_BACKGROUND` samples that have an unambiguous `canonical_class` and were evaluated by the model (`PREDICTION_AVAILABLE` or `ABSTAIN`). **Abstentions count as incorrect.** Ambiguous labels (e.g., `Corn leaf blight`: `20` evaluated in `dev`, `36` evaluated in `held_out`) are excluded from disease accuracy, while `INVALID_IMAGE` rejections are reported separately.
2. **Crop Identification Accuracy & Wrong-Crop Acceptance:** Computed across all evaluated supported-crop records with a known `ground_truth_crop` (`434` in `dev`, `791` in `held_out`), including ambiguous `Corn leaf blight` samples whose crop (`Corn`) is unambiguous. A wrong-crop acceptance occurs when `prediction_status == "PREDICTION_AVAILABLE"` and `normalized(predicted_crop) != normalized(true_crop)`.
3. **False Acceptance Rate (FAR):** Computed separately for `UNRELATED_NO_LEAF`, `MULTI_PLANT_SCENE`, `UNSUPPORTED_CROP`, and combined negative sets:
   - **Conditional FAR:** `Accepted predictions / Successfully evaluated images` (`PREDICTION_AVAILABLE` + `ABSTAIN`).
   - **End-to-End FAR:** `Accepted predictions / Total benchmark images` (treats `INVALID_IMAGE` rejections as rejected inputs).
4. **False Rejection Rate (FRR):** Computed separately for `SUPPORTED_DISEASE_LEAF`, `HEALTHY_LEAF`, `FIELD_COMPLEX_BACKGROUND`, and combined valid leaves:
   - **Conditional FRR:** `Abstentions / Successfully evaluated valid supported leaf images`.
   - **End-to-End Rejection Rate:** `(Abstentions + INVALID_IMAGE rejections) / Total valid supported leaf images` (does **not** count `ERROR` exceptions as abstentions).
5. **Expected Calibration Error (ECE):** Computed over 15 equal-width bins (`[0.0, 1/15]` and `(i/15, (i+1)/15]`; empty bins contribute `0`) using $\text{ECE} = \sum_{b=1}^{15} \frac{n_b}{N} |\text{acc}(b) - \text{conf}(b)|$ on all evaluated valid labelled samples ($N=414$ `dev`, $N=755$ `held_out`). For `ABSTAIN` records, the model's underlying top-1 `confidence` and `predicted_class == true_class` are used (abstentions are not assigned artificial `0.0` confidence). Accepted-only ECE is reported separately as a selective-calibration metric.
6. **OOD AUROC:** Defined with `OOD score = 1 - Maximum Softmax Probability` (OOD as the positive class, valid leaf as negative) using exact Mann-Whitney U with `0.5` tie credit — mathematically equivalent to MSP with valid leaves positive. **Energy and full-entropy OOD AUROC are NOT COMPUTABLE with the current exposed interface** because `CropDiseasePredictor.predict()` does not expose raw logits or the full 38-class distribution. Note that exposed MSP AUROC (~`0.57`) is near-random and is **not** a reliable OOD detector.
7. **Failed Images & Null Annotations:** Missing or corrupt images (`ERROR` / `INVALID_IMAGE`) are logged and tracked separately without aborting evaluation. Unknown visual attributes (`""` / `None`) are preserved as `null` and never coerced to `false`.
8. **Strict Held-Out Separation:** `held_out_eval_manifest.csv` is strictly for independent reporting and must **never** be used for threshold selection, hyperparameter tuning, or calibration fitting.

---

## 5. Current Limitations

- `Orange` has 0 external samples; `Wheat` has only 10 samples (exploratory only).
- `27` of `38` canonical classes are mapped from PlantDoc; `60` `Corn leaf blight` samples remain unmapped due to label ambiguity.
- Visual attributes such as `has_person`, `has_animal`, and `leaf_occluded` are `null` for all PlantDoc/Rice/Wheat/Cotton images.
