"""Classification evaluation metrics & nonparametric statistical tests."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute full suite of binary classification metrics matching & extending paper Eqs. 32-36."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAcc": float(balanced_accuracy_score(y_true, y_pred)),
        "Sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "TN": float(tn),
        "FP": float(fp),
        "FN": float(fn),
        "TP": float(tp),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            out["AUC"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            out["AUC"] = 0.5
    else:
        out["AUC"] = float("nan")
    return out


def wilcoxon_compare(ref_vals: np.ndarray, other_vals: np.ndarray, alpha: float = 0.05) -> Tuple[float, str]:
    """Two-sided Wilcoxon signed-rank test (lower is better for minimization)."""
    a = np.asarray(ref_vals, dtype=float)
    b = np.asarray(other_vals, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0, atol=1e-12):
        return 1.0, "="
    try:
        _, p = wilcoxon(a, b, zero_method="wilcox")
    except ValueError:
        return 1.0, "="
    p = float(p)
    if p >= alpha:
        return p, "="
    # Lower mean -> reference is better (+)
    return p, ("+" if np.mean(a) < np.mean(b) else "-")


def friedman_ranks(matrix: np.ndarray, minimize: bool = True) -> Tuple[np.ndarray, float, float]:
    """Compute average Friedman ranks across problems (rows) x algorithms (cols)."""
    arr = np.asarray(matrix, dtype=float)
    if not minimize:
        arr = -arr
    ranks = np.array([rankdata(row, method="average") for row in arr])
    avg_ranks = np.mean(ranks, axis=0)
    try:
        stat, p = friedmanchisquare(*[arr[:, j] for j in range(arr.shape[1])])
    except ValueError:
        stat, p = 0.0, 1.0
    return avg_ranks, float(stat), float(p)
