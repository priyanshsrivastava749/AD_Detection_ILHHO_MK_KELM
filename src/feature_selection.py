"""Discrete ILHHO-KELM (Base Paper) & ILHHO-MK-KELM++ (Improved) Feature Selection Wrappers.

Strictly leakage-free protocol:
  - Scaling to [-1, 1] is fitted INSIDE each training fold only (never global).
  - Feature selection fitness is computed strictly on the training fold via:
      * Base ILHHO-KELM : inner 3-fold CV accuracy (or exact LOO for speed/parity ablation),
                          fitness = 0.95*(1-Acc) + 0.05*(f/F) (Eq. 31), V-shaped transfer (Eq. 29).
      * Improved variants: exact closed-form LOO balanced accuracy + MCC-aware fitness,
                           class-weighted W-KELM, tuned (C, gamma), and Modality-Balanced
                           Multi-Kernel KELM (MK-W-KELM) so CSF (3 dims) is not drowned out
                           by MRI (93 dims) + PET (93 dims).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from config import FITNESS_W, PAPER_KELM_C, PAPER_KELM_SIGMA_BW
from kelm import KELMClassifier, MultiKernelKELMClassifier
from optimizers import _iterative_map_init, _leo_candidate, _levy_flight


def v_shaped_transfer(x: np.ndarray) -> np.ndarray:
    """Eq. 29: T(x) = |x / sqrt(1 + x^2)|."""
    return np.abs(x / np.sqrt(1.0 + x ** 2))


def sigmoid_transfer(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def _ensure_nonempty(mask: np.ndarray, cont_x: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        mask = mask.copy()
        mask[int(np.argmax(np.abs(cont_x)))] = True
    return mask


def _fit_minmax_neg1_pos1(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mn = np.min(X_tr, axis=0)
    mx = np.max(X_tr, axis=0)
    span = np.where((mx - mn) < 1e-12, 1.0, mx - mn)
    X_tr_s = 2.0 * (X_tr - mn) / span - 1.0
    X_te_s = np.clip(2.0 * (X_te - mn) / span - 1.0, -2.5, 2.5)
    return X_tr_s, X_te_s


def _tune_single_kelm_loo(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    class_weighted: bool = False,
    balanced: bool = False,
) -> Tuple[float, float]:
    """Fast exact LOO grid search for (C, gamma) strictly on training fold."""
    best_score = -1.0
    best_c, best_g = 10.0, 1.0 / max(X_tr.shape[1], 1)
    d2 = cdist(X_tr, X_tr, metric="sqeuclidean")
    pos = d2[d2 > 0]
    med = float(np.median(pos)) if len(pos) > 0 else float(X_tr.shape[1])
    base_g = 1.0 / max(med, 1e-6)
    for C in (1.0, 10.0, 88.0, 256.0):
        for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
            g = base_g * mult
            Omega = np.exp(-g * d2)
            pred, _ = MultiKernelKELMClassifier.loo_from_gram(Omega, y_tr, C=C, class_weighted=class_weighted)
            sc = balanced_accuracy_score(y_tr, pred) if balanced else accuracy_score(y_tr, pred)
            if sc > best_score:
                best_score = float(sc)
                best_c, best_g = C, g
    return best_c, best_g


def _tune_multikernel_loo(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mask: np.ndarray,
    modality_slices: Dict[str, List[int]],
    class_weighted: bool = True,
) -> Tuple[float, float, Dict[str, float]]:
    """Fast exact LOO tuning of C, gamma_scale, and modality weights on active mask."""
    active_d2: Dict[str, np.ndarray] = {}
    base_g: Dict[str, float] = {}
    for m, idxs in modality_slices.items():
        sub = [j for j in idxs if mask[j]]
        if sub:
            d2 = cdist(X_tr[:, sub], X_tr[:, sub], metric="sqeuclidean")
            pos = d2[d2 > 0]
            med = float(np.median(pos)) if len(pos) > 0 else float(len(sub))
            active_d2[m] = d2
            base_g[m] = 1.0 / max(med, 1e-6)

    if not active_d2:
        return 10.0, 1.0, {m: 1.0 for m in modality_slices}

    mods = list(active_d2.keys())
    if len(mods) == 1:
        weight_grid = [{mods[0]: 1.0}]
    elif set(mods) == {"MRI", "PET", "CSF"}:
        weight_grid = [
            {"MRI": 0.40, "PET": 0.40, "CSF": 0.20},
            {"MRI": 0.45, "PET": 0.40, "CSF": 0.15},
            {"MRI": 0.34, "PET": 0.33, "CSF": 0.33},
            {"MRI": 0.50, "PET": 0.35, "CSF": 0.15},
            {"MRI": 0.45, "PET": 0.30, "CSF": 0.25},
        ]
    elif len(mods) == 2 and "CSF" in mods:
        other = [m for m in mods if m != "CSF"][0]
        weight_grid = [
            {other: 0.75, "CSF": 0.25},
            {other: 0.65, "CSF": 0.35},
            {other: 0.50, "CSF": 0.50},
        ]
    else:
        weight_grid = [
            {mods[0]: 0.50, mods[1]: 0.50},
            {mods[0]: 0.60, mods[1]: 0.40},
            {mods[0]: 0.40, mods[1]: 0.60},
        ]

    best_score = -1.0
    best_cfg = (10.0, 1.0, weight_grid[0])
    for gs in (0.5, 1.0, 2.0):
        g_dict = {m: base_g[m] * gs for m in mods}
        for wg in weight_grid:
            Omega = MultiKernelKELMClassifier.build_gram_from_precomputed(active_d2, wg, g_dict)
            for C in (1.0, 10.0, 88.0):
                pred, _ = MultiKernelKELMClassifier.loo_from_gram(Omega, y_tr, C=C, class_weighted=class_weighted)
                sc = 0.6 * balanced_accuracy_score(y_tr, pred) + 0.4 * accuracy_score(y_tr, pred)
                if sc > best_score:
                    best_score = float(sc)
                    best_cfg = (C, gs, wg)
    return best_cfg


def run_feature_selection_fold(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    variant: str = "base",
    modality_slices: Optional[Dict[str, List[int]]] = None,
    pop_size: int = 18,
    max_iters: int = 25,
    w_acc: float = FITNESS_W,
    seed: int = 42,
) -> Dict:
    """Run one train/test fold with strictly leakage-free scaling, selection, and evaluation.

    Supported variants:
      - "base"          : Paper ILHHO (IM + HHO + LEO, V-shaped transfer Eq. 29) + KELM
                          with bandwidth sigma=1024, C=88, inner 3-fold CV accuracy fitness.
      - "base_hho"      : Original HHO + same base KELM (for wrapper ablation).
      - "imp_opt"       : ILHHO++ (adaptive cosine energy + QOBL + stagnation LEO) + base KELM.
      - "imp_tuned"     : ILHHO++ + LOO-tuned RBF KELM (fixed gamma=1024 underflow eliminated).
      - "imp_weighted"  : ILHHO++ + LOO-tuned Class-Weighted KELM + Balanced fitness.
      - "imp_full"      : Full ILHHO-MK-KELM++ (ILHHO++ + Multi-Kernel Modality-Balanced
                          Weighted KELM + Balanced LOO fitness + sparse regularization).
    """
    rng = np.random.default_rng(seed)
    X_tr, X_te = _fit_minmax_neg1_pos1(X_train_raw, X_test_raw)
    n_samples, dim = X_tr.shape

    use_im = variant != "base_hho"
    use_leo = variant != "base_hho"
    improved_opt = variant in ("imp_opt", "imp_tuned", "imp_weighted", "imp_full")
    tuned_kelm = variant in ("imp_tuned", "imp_weighted", "imp_full")
    class_weighted = variant in ("imp_weighted", "imp_full")
    use_multikernel = variant == "imp_full" and modality_slices is not None and len(modality_slices) > 0
    balanced_fit = variant in ("imp_weighted", "imp_full")

    # Determine fixed kernel parameters for base/imp_opt or initial scale for tuned
    if tuned_kelm and not use_multikernel:
        init_c, init_g = _tune_single_kelm_loo(X_tr, y_tr_safe := y_train, class_weighted=class_weighted, balanced=balanced_fit)
        k_mode = "gamma"
    else:
        init_c, init_g = PAPER_KELM_C, PAPER_KELM_SIGMA_BW
        k_mode = "bandwidth"

    # Pre-split inner 3-fold CV for exact base variant; LOO for improved (fast & exact)
    inner_splits = None
    if not tuned_kelm:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        inner_splits = list(skf.split(X_tr, y_train))

    def eval_mask(mask: np.ndarray) -> float:
        cols = np.flatnonzero(mask)
        f_cnt = len(cols)
        if f_cnt == 0:
            return 1.0
        Xs = X_tr[:, cols]
        if use_multikernel:
            # Fast dimension-normalized multi-kernel Gram on active features
            d2_dict: Dict[str, np.ndarray] = {}
            g_dict: Dict[str, float] = {}
            for m, idxs in modality_slices.items():
                sub = [j for j in idxs if mask[j]]
                if sub:
                    d2 = cdist(X_tr[:, sub], X_tr[:, sub], metric="sqeuclidean")
                    d2_dict[m] = d2
                    g_dict[m] = 1.0 / max(float(len(sub)), 1.0)
            w_dict = {m: (0.42 if m in ("MRI", "PET") else 0.16) for m in d2_dict}
            Omega = MultiKernelKELMClassifier.build_gram_from_precomputed(d2_dict, w_dict, g_dict)
            pred, _ = MultiKernelKELMClassifier.loo_from_gram(Omega, y_train, C=10.0, class_weighted=True)
            acc = 0.6 * balanced_accuracy_score(y_train, pred) + 0.4 * accuracy_score(y_train, pred)
        elif tuned_kelm:
            # Dimension-adapted gamma keeps kernel responsive as subset shrinks
            g_eff = init_g * (dim / max(f_cnt, 1))
            pred, _ = KELMClassifier.loo_predictions(
                Xs, y_train, C=init_c, gamma=g_eff, kernel_mode="gamma", class_weighted=class_weighted
            )
            acc = (0.6 * balanced_accuracy_score(y_train, pred) + 0.4 * accuracy_score(y_train, pred)) if balanced_fit else accuracy_score(y_train, pred)
        else:
            scores = []
            for tr_i, va_i in inner_splits:
                clf = KELMClassifier(C=init_c, gamma=init_g, kernel_mode=k_mode, class_weighted=False)
                clf.fit(Xs[tr_i], y_train[tr_i])
                p = clf.predict(Xs[va_i])
                scores.append(accuracy_score(y_train[va_i], p))
            acc = float(np.mean(scores))

        return float(w_acc * (1.0 - acc) + (1.0 - w_acc) * (f_cnt / dim))

    # Initialize continuous population in [-4, 4] and binary masks
    lb, ub = -4.0, 4.0
    if use_im:
        cont_pop = _iterative_map_init(pop_size, dim, lb, ub, rng)
    else:
        cont_pop = rng.uniform(lb, ub, size=(pop_size, dim))

    # Binary masks initialized via transfer probability
    bin_pop = np.empty((pop_size, dim), dtype=bool)
    fit = np.empty(pop_size, dtype=float)
    for i in range(pop_size):
        probs = sigmoid_transfer(cont_pop[i]) if improved_opt else v_shaped_transfer(cont_pop[i])
        bin_pop[i] = _ensure_nonempty(rng.random(dim) < probs, cont_pop[i])
        fit[i] = eval_mask(bin_pop[i])

    # Evaluate cache to speed up repeated masks
    mask_cache = {bin_pop[i].tobytes(): fit[i] for i in range(pop_size)}

    def cached_eval(mask: np.ndarray) -> float:
        key = mask.tobytes()
        if key not in mask_cache:
            mask_cache[key] = eval_mask(mask)
        return mask_cache[key]

    best_idx = int(np.argmin(fit))
    best_c = cont_pop[best_idx].copy()
    best_mask = bin_pop[best_idx].copy()
    best_f = float(fit[best_idx])
    convergence = [best_f]
    stall = 0
    midpoint = 0.0

    for it in range(max_iters):
        prev_best = best_f
        progress = it / max(max_iters, 1)
        x_m = np.mean(cont_pop, axis=0)
        for i in range(pop_size):
            e0 = 2.0 * rng.random() - 1.0
            e = (2.0 * e0 * (np.cos(0.5 * np.pi * progress) ** 1.2)) if improved_opt else (2.0 * e0 * (1.0 - progress))
            abs_e = abs(e)
            if abs_e >= 1.0:
                if rng.random() >= 0.5:
                    xr = cont_pop[int(rng.integers(0, pop_size))]
                    cand_c = xr - rng.random() * np.abs(xr - 2.0 * rng.random() * cont_pop[i])
                else:
                    cand_c = (best_c - x_m) - rng.random() * (lb + rng.random() * (ub - lb))
            else:
                r = rng.random()
                j_jump = 2.0 * (1.0 - rng.random())
                if r >= 0.5 and abs_e >= 0.5:
                    cand_c = (best_c - cont_pop[i]) - e * np.abs(j_jump * best_c - cont_pop[i])
                elif r >= 0.5:
                    cand_c = best_c - e * np.abs(best_c - cont_pop[i])
                else:
                    tgt = cont_pop[i] if abs_e >= 0.5 else x_m
                    y_c = best_c - e * np.abs(j_jump * best_c - tgt)
                    cand_c = y_c + rng.random(dim) * _levy_flight(dim, rng) if rng.random() < 0.5 else y_c
            cand_c = np.clip(cand_c, lb, ub)

            if improved_opt:
                # Hybrid transfer: preserves good features better than pure V-shape flip
                p_sel = 0.65 * sigmoid_transfer(cand_c) + 0.35 * v_shaped_transfer(cand_c)
                cand_m = np.where(rng.random(dim) < 0.25, rng.random(dim) < p_sel, best_mask)
            else:
                # Standard Eq. 30 with Mirjalili & Lewis [0, 1] rand (fixes paper's [-1, 1] typo)
                tf = v_shaped_transfer(cand_c)
                flip = rng.random(dim) < tf
                cand_m = np.where(flip, ~bin_pop[i], bin_pop[i])
            cand_m = _ensure_nonempty(cand_m, cand_c)
            f_new = cached_eval(cand_m)
            if f_new <= fit[i]:
                cont_pop[i] = cand_c
                bin_pop[i] = cand_m
                fit[i] = f_new
                if f_new < best_f:
                    best_f = f_new
                    best_c = cand_c.copy()
                    best_mask = cand_m.copy()

        # LEO step
        if use_leo:
            p_leo = min(0.85, 0.55 + 0.06 * stall) if improved_opt else 0.66
            if rng.random() < p_leo:
                xl_c = _leo_candidate(cont_pop, best_c, lb, ub, it, max_iters, rng)
                if improved_opt:
                    p_sel = sigmoid_transfer(xl_c)
                    xl_m = np.where(rng.random(dim) < 0.35, rng.random(dim) < p_sel, best_mask)
                else:
                    xl_m = np.where(rng.random(dim) < v_shaped_transfer(xl_c), ~best_mask, best_mask)
                xl_m = _ensure_nonempty(xl_m, xl_c)
                f_l = cached_eval(xl_m)
                w_idx = int(np.argmax(fit))
                if f_l < fit[w_idx]:
                    cont_pop[w_idx] = xl_c
                    bin_pop[w_idx] = xl_m
                    fit[w_idx] = f_l
                    if f_l < best_f:
                        best_f = f_l
                        best_c = xl_c.copy()
                        best_mask = xl_m.copy()

        # Elite-guided QOBL on stagnation (ILHHO++ only)
        if improved_opt and stall >= 2:
            w_idx = int(np.argmax(fit))
            x_opp = (lb + ub) - cont_pop[w_idx]
            lo, hi = np.minimum(midpoint, x_opp), np.maximum(midpoint, x_opp)
            xq_c = np.clip(rng.uniform(lo, hi), lb, ub)
            xq_m = _ensure_nonempty(rng.random(dim) < sigmoid_transfer(xq_c), xq_c)
            f_q = cached_eval(xq_m)
            if f_q < fit[w_idx]:
                cont_pop[w_idx] = xq_c
                bin_pop[w_idx] = xq_m
                fit[w_idx] = f_q
                if f_q < best_f:
                    best_f = f_q
                    best_c = xq_c.copy()
                    best_mask = xq_m.copy()

        stall = 0 if best_f < prev_best - 1e-12 else stall + 1
        convergence.append(best_f)

    # Fit final classifier on training fold with best selected subset
    cols = np.flatnonzero(best_mask)
    if use_multikernel:
        best_c_k, best_gs, best_wg = _tune_multikernel_loo(X_tr, y_train, best_mask, modality_slices, class_weighted=True)
        clf = MultiKernelKELMClassifier(
            modality_slices=modality_slices,
            C=best_c_k,
            gamma_scale=best_gs,
            modality_weights=best_wg,
            class_weighted=True,
        )
        clf.fit(X_tr, y_train, selected_mask=best_mask)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]
    elif tuned_kelm:
        fin_c, fin_g = _tune_single_kelm_loo(X_tr[:, cols], y_train, class_weighted=class_weighted, balanced=balanced_fit)
        clf = KELMClassifier(C=fin_c, gamma=fin_g, kernel_mode="gamma", class_weighted=class_weighted)
        clf.fit(X_tr[:, cols], y_train)
        y_pred = clf.predict(X_te[:, cols])
        y_prob = clf.predict_proba(X_te[:, cols])[:, 1]
    else:
        clf = KELMClassifier(C=init_c, gamma=init_g, kernel_mode=k_mode, class_weighted=False)
        clf.fit(X_tr[:, cols], y_train)
        y_pred = clf.predict(X_te[:, cols])
        y_prob = clf.predict_proba(X_te[:, cols])[:, 1]

    return {
        "y_true": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "selected_mask": best_mask,
        "n_selected": int(len(cols)),
        "best_fitness": float(best_f),
        "convergence": convergence,
    }
