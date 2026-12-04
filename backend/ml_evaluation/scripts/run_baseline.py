"""
CLI entrypoint to run the standalone baseline evaluation on dev and/or held_out splits.

Usage (from repository root):
  backend/.venv/Scripts/python.exe -m backend.ml_evaluation.scripts.run_baseline --split all
"""

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml_evaluation.evaluator.inference import BaselineInferenceAdapter
from backend.ml_evaluation.evaluator.reporting import generate_all_reports
from backend.ml_evaluation.evaluator.runner import evaluate_split

EVAL_ROOT = PROJECT_ROOT / "backend" / "ml_evaluation"
DATASETS_DIR = EVAL_ROOT / "datasets"
MANIFESTS_DIR = EVAL_ROOT / "manifests"
RESULTS_DIR = EVAL_ROOT / "results"
REPORTS_DIR = EVAL_ROOT / "reports"


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ap = argparse.ArgumentParser(description="Run AgroVision Baseline Evaluation")
    ap.add_argument(
        "--split",
        choices=["dev", "held_out", "all"],
        default="all",
        help="Which manifest split to evaluate (default: all)",
    )
    args = ap.parse_args()

    adapter = BaselineInferenceAdapter()
    dev_summary = None
    held_summary = None

    if args.split in ("dev", "all"):
        dev_summary = evaluate_split(
            split_name="dev",
            manifest_path=MANIFESTS_DIR / "dev_calibration_manifest.csv",
            datasets_dir=DATASETS_DIR,
            output_dir=RESULTS_DIR / "dev",
            adapter=adapter,
        )

    if args.split in ("held_out", "all"):
        held_summary = evaluate_split(
            split_name="held_out",
            manifest_path=MANIFESTS_DIR / "held_out_eval_manifest.csv",
            datasets_dir=DATASETS_DIR,
            output_dir=RESULTS_DIR / "held_out",
            adapter=adapter,
        )

    generate_all_reports(
        reports_dir=REPORTS_DIR,
        dev_summary=dev_summary,
        held_summary=held_summary,
    )
    logging.info("Baseline evaluation and report generation complete.")


if __name__ == "__main__":
    main()
