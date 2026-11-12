"""
Steganalysis Statistical Evaluation Metrics Module
Implements standard academic steganalysis performance criteria:
- Minimal average decision error (P_E = min (P_FA + P_MD) / 2)
- ROC curve generation and Area Under Curve (AUC)
- Deflection coefficient D
- Confusion matrix and classification diagnostics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import numpy as np


@dataclass(frozen=True)
class DetectionMetrics:
    """Holds comprehensive statistical performance metrics for a steganalysis detector."""
    accuracy: float
    error_probability_pe: float
    false_alarm_rate_pfa: float
    missed_detection_rate_pmd: float
    true_positive_rate: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    deflection_d: float
    confusion_matrix: Dict[str, int]
    threshold_used: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "error_probability_pe": round(self.error_probability_pe, 4),
            "false_alarm_rate_pfa": round(self.false_alarm_rate_pfa, 4),
            "missed_detection_rate_pmd": round(self.missed_detection_rate_pmd, 4),
            "true_positive_rate": round(self.true_positive_rate, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
            "roc_auc": round(self.roc_auc, 4),
            "deflection_d": round(self.deflection_d, 4),
            "confusion_matrix": self.confusion_matrix,
            "threshold_used": round(self.threshold_used, 4),
        }


def compute_roc_curve(
    y_true: np.ndarray | List[int],
    y_scores: np.ndarray | List[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes Receiver Operating Characteristic (ROC) curve coordinates and Area Under Curve (AUC).

    Args:
        y_true: Ground truth binary labels (0 = Cover, 1 = Stego).
        y_scores: Predicted probabilities / decision values for class 1 (Stego).

    Returns:
        Tuple of (fpr, tpr, thresholds, auc).
        - fpr: False Positive Rate (P_FA) array.
        - tpr: True Positive Rate (1 - P_MD) array.
        - thresholds: Decision thresholds.
        - auc: Area Under the ROC Curve.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    scores_arr = np.asarray(y_scores, dtype=np.float64)

    if len(y_true_arr) != len(scores_arr):
        raise ValueError(f"Length mismatch: y_true ({len(y_true_arr)}) vs y_scores ({len(scores_arr)})")

    n_pos = np.sum(y_true_arr == 1)
    n_neg = np.sum(y_true_arr == 0)

    if n_pos == 0 or n_neg == 0:
        # Single-class edge case
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.5

    # Sort descending by score
    desc_order = np.argsort(scores_arr)[::-1]
    y_sorted = y_true_arr[desc_order]
    scores_sorted = scores_arr[desc_order]

    # Find unique threshold cutoffs
    distinct_indices = np.where(np.diff(scores_sorted))[0]
    threshold_indices = np.concatenate([distinct_indices, [len(scores_sorted) - 1]])

    tps = np.cumsum(y_sorted == 1)[threshold_indices]
    fps = np.cumsum(y_sorted == 0)[threshold_indices]

    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    thresholds = np.concatenate([[scores_sorted[0] + 1.0], scores_sorted[threshold_indices]])

    # Trapezoidal rule for AUC (using numpy.trapezoid in numpy 2.x with fallback to trapz)
    trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(trapz_func(tpr, fpr))
    return fpr, tpr, thresholds, float(np.clip(auc, 0.0, 1.0))


def compute_minimal_average_decision_error(
    fpr: np.ndarray,
    tpr: np.ndarray,
) -> float:
    """
    Computes the minimal average decision error P_E commonly used in academic steganalysis:
    P_E = min_{P_FA} (P_FA + P_MD) / 2 = min_{P_FA} (P_FA + (1 - P_TP)) / 2

    A random guesser achieves P_E = 0.5 (ideal steganography resistance).
    A perfect detector achieves P_E = 0.0.
    """
    pmd = 1.0 - tpr
    p_e_values = (fpr + pmd) / 2.0
    return float(np.min(p_e_values))


def compute_deflection_coefficient(
    cover_scores: np.ndarray | List[float],
    stego_scores: np.ndarray | List[float],
) -> float:
    """
    Computes the statistical deflection coefficient D between cover and stego score distributions:
    D = (E[Stego] - E[Cover])^2 / ((Var[Cover] + Var[Stego]) / 2)

    Measures the signal-to-noise separation between the steganographic payload and carrier noise.
    Higher D indicates easier detection; D near 0 indicates high imperceptibility.
    """
    cov_arr = np.asarray(cover_scores, dtype=np.float64)
    stego_arr = np.asarray(stego_scores, dtype=np.float64)

    if len(cov_arr) == 0 or len(stego_arr) == 0:
        return 0.0

    mean_cov = np.mean(cov_arr)
    mean_stego = np.mean(stego_arr)
    var_cov = np.var(cov_arr)
    var_stego = np.var(stego_arr)

    pooled_var = (var_cov + var_stego) / 2.0
    if pooled_var < 1e-12:
        return 0.0

    d = float(((mean_stego - mean_cov) ** 2) / pooled_var)
    return d


def compute_detection_metrics(
    y_true: np.ndarray | List[int],
    y_scores: np.ndarray | List[float],
    threshold: float = 0.5,
) -> DetectionMetrics:
    """
    Computes full steganalysis detection diagnostics for a binary classifier.

    Args:
        y_true: True binary labels (0 = Cover, 1 = Stego).
        y_scores: Continuous detection probabilities in [0.0, 1.0].
        threshold: Classification cutoff (default 0.5).

    Returns:
        DetectionMetrics dataclass holding all statistical criteria.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    scores_arr = np.asarray(y_scores, dtype=np.float64)

    if len(y_true_arr) == 0 or len(scores_arr) == 0:
        raise ValueError("Cannot compute detection metrics on empty input arrays.")

    y_pred = (scores_arr >= threshold).astype(np.int32)

    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))

    total = len(y_true_arr)
    accuracy = (tp + tn) / total if total > 0 else 0.0

    n_pos = tp + fn
    n_neg = tn + fp

    pfa = fp / n_neg if n_neg > 0 else 0.0
    pmd = fn / n_pos if n_pos > 0 else 0.0
    tpr = tp / n_pos if n_pos > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # ROC and P_E calculation
    fpr, tpr_curve, _, roc_auc = compute_roc_curve(y_true_arr, scores_arr)
    pe = compute_minimal_average_decision_error(fpr, tpr_curve)

    # Deflection calculation
    cover_sc = scores_arr[y_true_arr == 0]
    stego_sc = scores_arr[y_true_arr == 1]
    deflection = compute_deflection_coefficient(cover_sc, stego_sc)

    return DetectionMetrics(
        accuracy=float(accuracy),
        error_probability_pe=float(pe),
        false_alarm_rate_pfa=float(pfa),
        missed_detection_rate_pmd=float(pmd),
        true_positive_rate=float(tpr),
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1),
        roc_auc=float(roc_auc),
        deflection_d=float(deflection),
        confusion_matrix={"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        threshold_used=float(threshold),
    )
