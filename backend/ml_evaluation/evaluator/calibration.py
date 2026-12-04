"""
Calibration (Expected Calibration Error) and OOD AUROC metrics for AgroVision evaluation.
"""

from typing import Any, Dict, List, Optional
import numpy as np


def compute_ece(
    confidences: List[float],
    correctness: List[int],
    num_bins: int = 15,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) using equal-width bins over [0.0, 1.0].
    Matches the 15-bin formulation in ml/train_agrovision.py.
    """
    n = len(confidences)
    if n == 0:
        return {
            "n": 0,
            "num_bins": num_bins,
            "ece": None,
            "bins": [],
        }

    conf_arr = np.asarray(confidences, dtype=np.float64)
    corr_arr = np.asarray(correctness, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)

    ece_val = 0.0
    bins_info = []
    for idx in range(num_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == 0:
            mask = (conf_arr >= lo) & (conf_arr <= hi)
        else:
            mask = (conf_arr > lo) & (conf_arr <= hi)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf_arr[mask]))
            avg_acc = float(np.mean(corr_arr[mask]))
            gap = abs(avg_conf - avg_acc)
            ece_val += (count / n) * gap
        else:
            avg_conf = None
            avg_acc = None
            gap = None

        bins_info.append({
            "bin_index": idx,
            "bin_lower": round(lo, 4),
            "bin_upper": round(hi, 4),
            "count": count,
            "avg_confidence": round(avg_conf, 4) if avg_conf is not None else None,
            "avg_accuracy": round(avg_acc, 4) if avg_acc is not None else None,
            "gap": round(gap, 4) if gap is not None else None,
        })

    return {
        "n": n,
        "num_bins": num_bins,
        "ece": round(float(ece_val), 6),
        "bins": bins_info,
    }


def compute_msp_ood_auroc(
    in_domain_confidences: List[float],
    ood_confidences: List[float],
) -> Optional[float]:
    """
    Compute AUROC for Out-of-Distribution detection using exposed Maximum Softmax Probability (MSP).

    Defines OOD score = 1.0 - MSP, with OOD samples as the positive class and in-domain
    valid leaf samples as the negative class, via exact Mann-Whitney U rank statistic
    (0.5 credit for ties). Mathematically equivalent to P(MSP_in > MSP_ood) + 0.5 * P(MSP_in == MSP_ood).
    Returns None if either group is empty.
    """
    if not in_domain_confidences or not ood_confidences:
        return None

    ood_scores_pos = 1.0 - np.asarray(ood_confidences, dtype=np.float64)
    in_domain_scores_neg = 1.0 - np.asarray(in_domain_confidences, dtype=np.float64)
    # Pairwise comparison with 0.5 credit for ties: OOD (positive) > in-domain (negative)
    diff = ood_scores_pos[:, None] - in_domain_scores_neg[None, :]
    auroc = float(np.mean((diff > 0) + 0.5 * (diff == 0)))
    return round(auroc, 4)
