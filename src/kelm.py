"""Kernel Extreme Learning Machine (KELM), Weighted KELM, and Multi-Kernel KELM.

Implements:
  - Exact paper KELM (Eqs. 1-5 of Sheng et al., 2024):
      beta = (Omega + I/C)^{-1} T,  Omega_{ij} = K(x_i, x_j)
  - Supports both literal gamma exp(-gamma * ||x-y||^2) and MATLAB bandwidth
    convention exp(-||x-y||^2 / sigma) so we can diagnose the paper's gamma=1024 note.
  - Weighted KELM (W-KELM, Zong et al. 2013) for class imbalance (AD/NC vs MCI).
  - Modality-Balanced Multi-Kernel KELM (MK-KELM) so 3 CSF biomarkers are not
    drowned out in Euclidean distance by 93 MRI + 93 PET features!
  - Exact Leave-One-Out (LOO) residual estimator using the smoother matrix S = Omega (Omega + I/C)^{-1}.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float, mode: str = "gamma") -> np.ndarray:
    d2 = cdist(X1, X2, metric="sqeuclidean")
    if mode == "bandwidth":
        return np.exp(-d2 / max(gamma, 1e-12))
    return np.exp(-gamma * d2)


class KELMClassifier:
    """Binary / multiclass Kernel Extreme Learning Machine."""

    def __init__(
        self,
        C: float = 88.0,
        gamma: float = 0.05,
        kernel_mode: str = "gamma",
        class_weighted: bool = False,
    ):
        self.C = float(C)
        self.gamma = float(gamma)
        self.kernel_mode = kernel_mode
        self.class_weighted = class_weighted
        self.X_train_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.alpha_: Optional[np.ndarray] = None
        self.inv_mat_: Optional[np.ndarray] = None
        self.T_: Optional[np.ndarray] = None

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        classes = np.unique(y)
        self.classes_ = classes
        n = len(y)
        k = len(classes)
        T = -np.ones((n, k), dtype=float)
        for j, c in enumerate(classes):
            T[y == c, j] = 1.0
        return T

    def _reg_diag(self, y: np.ndarray) -> np.ndarray:
        n = len(y)
        if not self.class_weighted:
            return np.full(n, 1.0 / max(self.C, 1e-12), dtype=float)
        classes, counts = np.unique(y, return_counts=True)
        weight_map = {c: n / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
        w = np.array([weight_map[yi] for yi in y], dtype=float)
        return 1.0 / (max(self.C, 1e-12) * np.maximum(w, 1e-12))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KELMClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.X_train_ = X
        T = self._encode_targets(y)
        self.T_ = T
        Omega = rbf_kernel(X, X, self.gamma, self.kernel_mode)
        A = Omega.copy()
        A[np.diag_indices_from(A)] += self._reg_diag(y) + 1e-10
        try:
            self.alpha_ = np.linalg.solve(A, T)
            self.inv_mat_ = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            self.inv_mat_ = np.linalg.pinv(A)
            self.alpha_ = self.inv_mat_ @ T
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        K_test = rbf_kernel(X, self.X_train_, self.gamma, self.kernel_mode)
        return K_test @ self.alpha_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_scores(X)
        idx = np.argmax(scores, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_scores(X)
        # Stable softmax calibration over bipolar decision margins
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        ex = np.exp(np.clip(2.0 * shifted, -30.0, 30.0))
        return ex / np.sum(ex, axis=1, keepdims=True)

    @staticmethod
    def loo_predictions(
        X: np.ndarray,
        y: np.ndarray,
        C: float,
        gamma: float,
        kernel_mode: str = "gamma",
        class_weighted: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact closed-form Leave-One-Out predictions for KELM / W-KELM.

        For dual ridge (Omega + D) alpha = T, prediction on train set is T_hat = S T
        where S = I - D (Omega + D)^{-1}. Thus LOO residual is:
            T_i - T_hat_i^{LOO} = (T_i - T_hat_i) / (1 - S_{ii})
                                = (alpha_i * D_i) / (D_i * A^{-1}_{ii})
                                = alpha_i / A^{-1}_{ii}
        Super clean, numerically stable, and requires only ONE matrix inversion!
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        classes = np.unique(y)
        n = len(y)
        k = len(classes)
        T = -np.ones((n, k), dtype=float)
        for j, c in enumerate(classes):
            T[y == c, j] = 1.0

        Omega = rbf_kernel(X, X, gamma, kernel_mode)
        if class_weighted:
            _, counts = np.unique(y, return_counts=True)
            w_map = {c: n / (k * cnt) for c, cnt in zip(classes, counts)}
            d_reg = np.array([1.0 / (max(C, 1e-12) * w_map[yi]) for yi in y], dtype=float)
        else:
            d_reg = np.full(n, 1.0 / max(C, 1e-12), dtype=float)

        A = Omega.copy()
        A[np.diag_indices_from(A)] += d_reg + 1e-10
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(A)
        alpha = A_inv @ T
        diag_inv = np.maximum(np.diag(A_inv), 1e-12)[:, None]
        T_loo = T - (alpha / diag_inv)
        y_pred = classes[np.argmax(T_loo, axis=1)]
        return y_pred, T_loo


class MultiKernelKELMClassifier:
    """Modality-Balanced Multi-Kernel Weighted KELM (MK-W-KELM).

    Key mathematical fix for multimodal ADNI [MRI_93, PET_93, CSF_3]:
    Naive concatenation lets 93 MRI + 93 PET dimensions dominate RBF squared
    distances by 31x over 3 CSF biomarkers. Here each active modality computes
    its own dimension-normalized RBF kernel K_m, combined with modality weights w_m.
    """

    def __init__(
        self,
        modality_slices: Dict[str, List[int]],
        C: float = 10.0,
        gamma_scale: float = 1.0,
        modality_weights: Optional[Dict[str, float]] = None,
        class_weighted: bool = True,
    ):
        self.modality_slices = modality_slices
        self.C = float(C)
        self.gamma_scale = float(gamma_scale)
        self.modality_weights = modality_weights
        self.class_weighted = class_weighted
        self.X_train_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.alpha_: Optional[np.ndarray] = None
        self.eff_weights_: Dict[str, float] = {}
        self.eff_gammas_: Dict[str, float] = {}

    def _compute_kernel(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        fit_params: bool = False,
        selected_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n1, n2 = X1.shape[0], X2.shape[0]
        K_sum = np.zeros((n1, n2), dtype=float)
        active_mods: List[Tuple[str, List[int]]] = []
        for mod, idxs in self.modality_slices.items():
            if selected_mask is not None:
                sub = [j for j in idxs if selected_mask[j]]
            else:
                sub = list(idxs)
            if len(sub) > 0:
                active_mods.append((mod, sub))

        if not active_mods:
            return np.ones((n1, n2), dtype=float)

        if fit_params:
            self.eff_weights_ = {}
            self.eff_gammas_ = {}
            if self.modality_weights is None:
                # Balanced default prioritizing active imaging + CSF presence
                raw_w = {m: 1.0 for m, _ in active_mods}
            else:
                raw_w = {m: float(self.modality_weights.get(m, 1.0)) for m, _ in active_mods}
            w_tot = sum(raw_w.values()) or 1.0
            for m, sub in active_mods:
                self.eff_weights_[m] = raw_w[m] / w_tot
                d2 = cdist(X1[:, sub], X2[:, sub], metric="sqeuclidean")
                # Median-heuristic normalized by dimension (robust across 3 vs 93 features)
                pos = d2[d2 > 0]
                med = float(np.median(pos)) if len(pos) > 0 else float(len(sub))
                self.eff_gammas_[m] = self.gamma_scale / max(med, 1e-6)
                K_sum += self.eff_weights_[m] * np.exp(-self.eff_gammas_[m] * d2)
        else:
            for m, sub in active_mods:
                d2 = cdist(X1[:, sub], X2[:, sub], metric="sqeuclidean")
                K_sum += self.eff_weights_[m] * np.exp(-self.eff_gammas_[m] * d2)

        return K_sum

    @staticmethod
    def build_gram_from_precomputed(
        d2_dict: Dict[str, np.ndarray],
        mod_weights: Dict[str, float],
        gamma_scales: Dict[str, float],
    ) -> np.ndarray:
        """Fast helper to fuse precomputed per-modality squared distance matrices."""
        first = next(iter(d2_dict.values()))
        K = np.zeros_like(first, dtype=float)
        w_tot = sum(mod_weights[m] for m in d2_dict) or 1.0
        for m, d2 in d2_dict.items():
            K += (mod_weights[m] / w_tot) * np.exp(-gamma_scales[m] * d2)
        return K

    def fit(self, X: np.ndarray, y: np.ndarray, selected_mask: Optional[np.ndarray] = None) -> "MultiKernelKELMClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.X_train_ = X
        self.selected_mask_ = selected_mask
        classes = np.unique(y)
        self.classes_ = classes
        n, k = len(y), len(classes)
        T = -np.ones((n, k), dtype=float)
        for j, c in enumerate(classes):
            T[y == c, j] = 1.0

        Omega = self._compute_kernel(X, X, fit_params=True, selected_mask=selected_mask)
        if self.class_weighted:
            _, counts = np.unique(y, return_counts=True)
            w_map = {c: n / (k * cnt) for c, cnt in zip(classes, counts)}
            d_reg = np.array([1.0 / (max(self.C, 1e-12) * w_map[yi]) for yi in y], dtype=float)
        else:
            d_reg = np.full(n, 1.0 / max(self.C, 1e-12), dtype=float)

        A = Omega.copy()
        A[np.diag_indices_from(A)] += d_reg + 1e-10
        try:
            self.alpha_ = np.linalg.solve(A, T)
        except np.linalg.LinAlgError:
            self.alpha_ = np.linalg.pinv(A) @ T
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_kernel(np.asarray(X, dtype=float), self.X_train_, fit_params=False, selected_mask=self.selected_mask_)
        return K_test @ self.alpha_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_scores(X), axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_scores(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        ex = np.exp(np.clip(2.0 * shifted, -30.0, 30.0))
        return ex / np.sum(ex, axis=1, keepdims=True)

    @staticmethod
    def loo_from_gram(
        Omega: np.ndarray,
        y: np.ndarray,
        C: float,
        class_weighted: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        classes = np.unique(y)
        n, k = len(y), len(classes)
        T = -np.ones((n, k), dtype=float)
        for j, c in enumerate(classes):
            T[y == c, j] = 1.0

        if class_weighted:
            _, counts = np.unique(y, return_counts=True)
            w_map = {c: n / (k * cnt) for c, cnt in zip(classes, counts)}
            d_reg = np.array([1.0 / (max(C, 1e-12) * w_map[yi]) for yi in y], dtype=float)
        else:
            d_reg = np.full(n, 1.0 / max(C, 1e-12), dtype=float)

        A = Omega.copy()
        A[np.diag_indices_from(A)] += d_reg + 1e-10
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(A)
        alpha = A_inv @ T
        diag_inv = np.maximum(np.diag(A_inv), 1e-12)[:, None]
        T_loo = T - (alpha / diag_inv)
        return classes[np.argmax(T_loo, axis=1)], T_loo
