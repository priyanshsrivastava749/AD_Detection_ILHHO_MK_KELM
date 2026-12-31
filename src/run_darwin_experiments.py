"""Run full ILHHO-KELM replication + ILHHO-W-KELM++ improvement benchmark on REAL UCI DARWIN Alzheimer's data.

Dataset Provenance:
  DARWIN (Diagnosis AlzheimeR WIth haNdwriting), UCI ML Repository #732 (CC-BY 4.0)
  Cilia et al. (2022), 174 real participants: 89 AD patients ('P'), 85 healthy controls ('H'),
  450 real numeric handwriting kinematics features (ID column strictly excluded).

Strictly leakage-free 10-fold Stratified Cross-Validation (scaling, feature selection,
and hyperparameter tuning fit strictly on each training fold only).
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import CLS_DIR, DATA_DIR, RANDOM_SEED
from feature_selection import _fit_minmax_neg1_pos1, run_feature_selection_fold
from kelm import KELMClassifier, rbf_kernel
from metrics_utils import compute_binary_metrics

warnings.filterwarnings("ignore")

DARWIN_CSV = DATA_DIR / "darwin" / "data.csv"


def load_darwin():
    df = pd.read_csv(DARWIN_CSV)
    # Exclude ID column strictly to prevent leakage!
    feat_cols = [c for c in df.columns if c not in ("ID", "class")]
    X = df[feat_cols].to_numpy(dtype=float)
    y = (df["class"].to_numpy() == "P").astype(int)  # 1 = AD patient (89), 0 = Healthy (85)
    return X, y, feat_cols


def _eval_simple_elm(X_tr, y_tr, X_te, seed=42, n_hidden=100):
    rng = np.random.default_rng(seed)
    d = X_tr.shape[1]
    W = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, n_hidden))
    b = rng.normal(0.0, 0.5, size=(1, n_hidden))
    H_tr = np.tanh(X_tr @ W + b)
    H_te = np.tanh(X_te @ W + b)
    T = np.where(y_tr[:, None] == np.array([[0, 1]]), 1.0, -1.0)
    beta = np.linalg.pinv(H_tr.T @ H_tr + 0.1 * np.eye(n_hidden)) @ H_tr.T @ T
    scores = H_te @ beta
    ex = np.exp(np.clip(2.0 * (scores - scores.max(axis=1, keepdims=True)), -30, 30))
    return np.argmax(scores, axis=1), (ex / ex.sum(axis=1, keepdims=True))[:, 1]


def _summarize(fold_list):
    keys = ["Accuracy", "BalancedAcc", "Sensitivity", "Specificity", "Precision", "F1", "MCC", "Kappa", "AUC"]
    out = {}
    for k in keys:
        vals = [f[k] for f in fold_list]
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_sd"] = float(np.nanstd(vals, ddof=1))
    return out


def _run_wrapper_job(args):
    vcode, vlabel, X, y, feat_cols, pop_size, max_iters, seed = args
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    fms, all_yt, all_yp, all_prob, masks = [], [], [], [], []
    t0 = time.perf_counter()
    for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
        res = run_feature_selection_fold(
            X[tr_i], y[tr_i], X[te_i], y[te_i],
            variant=vcode,
            modality_slices=None,
            pop_size=pop_size,
            max_iters=max_iters,
            seed=seed + fi * 19,
        )
        m = compute_binary_metrics(res["y_true"], res["y_pred"], res["y_prob"])
        m["n_selected"] = res["n_selected"]
        fms.append(m)
        all_yt.append(res["y_true"])
        all_yp.append(res["y_pred"])
        all_prob.append(res["y_prob"])
        masks.append(res["selected_mask"])
    el = time.perf_counter() - t0
    yt, yp, prob = np.concatenate(all_yt), np.concatenate(all_yp), np.concatenate(all_prob)
    oof = compute_binary_metrics(yt, yp, prob)
    s = _summarize(fms)
    s["AvgSelected"] = float(np.mean([m["n_selected"] for m in fms]))
    s["TotalTime_s"] = float(el)
    s["FoldTime_s"] = float(el / 10.0)
    s["OOF_Accuracy"] = oof["Accuracy"]
    s["OOF_AUC"] = oof["AUC"]
    return {
        "VariantCode": vcode, "Model": vlabel, "summary": s, "fold_metrics": fms,
        "cm": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
        "fpr": roc_curve(yt, prob)[0], "tpr": roc_curve(yt, prob)[1],
        "mask_sum": np.vstack(masks).sum(axis=0),
    }


def main():
    t0 = time.perf_counter()
    X, y, feat_cols = load_darwin()
    print(f"[DARWIN] Real UCI AD dataset loaded: N={X.shape[0]} (AD={int(y.sum())}, H={int((1-y).sum())}), d={X.shape[1]} features", flush=True)

    # 1. Kernel-gamma diagnostic on REAL DARWIN (450 real features)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    diag_rows = []
    for label, c_val, g_val, mode in [
        ("Literal Eq.5: gamma=1024, C=88", 88.0, 1024.0, "gamma"),
        ("Bandwidth: sigma=1024, C=88",    88.0, 1024.0, "bandwidth"),
        ("Heuristic: gamma=1/d, C=88",     88.0, 1.0 / X.shape[1], "gamma"),
        ("Balanced RBF: gamma=0.01, C=10", 10.0, 0.01, "gamma"),
    ]:
        fms, offs = [], []
        for tr_i, te_i in skf.split(X, y):
            Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
            clf = KELMClassifier(C=c_val, gamma=g_val, kernel_mode=mode)
            clf.fit(Xtr, y[tr_i])
            fms.append(compute_binary_metrics(y[te_i], clf.predict(Xte), clf.predict_proba(Xte)[:, 1]))
            K = rbf_kernel(Xtr, Xtr, g_val, mode)
            offs.append(float(np.mean(K[~np.eye(len(K), dtype=bool)])))
        s = _summarize(fms)
        diag_rows.append({"Setting": label, "Mean_OffDiag_Kernel": float(np.mean(offs)), **s})
    pd.DataFrame(diag_rows).to_csv(CLS_DIR / "darwin_gamma_diagnostic.csv", index=False)

    # 2. Wrapper variants in parallel (4 single-threaded BLAS workers)
    variants = [
        ("base_hho",     "HHO-KELM (Base)",          16, 22),
        ("base",         "Base ILHHO-KELM",          16, 22),
        ("imp_opt",      "ILHHO++ + Base KELM",      16, 22),
        ("imp_tuned",    "ILHHO++ + LOO-Tuned KELM", 16, 22),
        ("imp_weighted", "Improved ILHHO-W-KELM++",  16, 22),
    ]
    jobs = [(vc, vl, X, y, feat_cols, ps, mi, RANDOM_SEED) for vc, vl, ps, mi in variants]
    print(f"[DARWIN] Running {len(jobs)} 10-fold CV wrapper variants...", flush=True)
    res_map = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_wrapper_job, jb) for jb in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            res_map[r["VariantCode"]] = r
            s = r["summary"]
            print(f"  -> {r['Model']:26s} | Acc={s['Accuracy_mean']:.4f} | BalAcc={s['BalancedAcc_mean']:.4f} | MCC={s['MCC_mean']:.4f} | AUC={s['OOF_AUC']:.4f} | f={s['AvgSelected']:.1f}/450 [{s['TotalTime_s']:.1f}s]", flush=True)

    rows, fold_rows = [], []
    cm_store, roc_store = {}, {}
    for vc, vl, _, _ in variants:
        r = res_map[vc]
        rows.append({"Dataset": "UCI DARWIN AD (Real)", "Model": vl, "VariantCode": vc, **r["summary"]})
        for fi_idx, fm in enumerate(r["fold_metrics"]):
            fold_rows.append({"Model": vl, "Fold": fi_idx + 1, **fm})
        if vc in ("base", "imp_weighted"):
            cm_store[f"DARWIN_{vc}"] = r["cm"]
            roc_store[f"DARWIN_{vc}_fpr"] = r["fpr"]
            roc_store[f"DARWIN_{vc}_tpr"] = r["tpr"]
            roc_store[f"DARWIN_{vc}_auc"] = np.array([r["summary"]["OOF_AUC"]])

    # Save top selected handwriting features (Base vs Improved)
    cnt_b = res_map["base"]["mask_sum"]
    cnt_i = res_map["imp_weighted"]["mask_sum"]
    feat_df = pd.DataFrame({
        "Feature": feat_cols,
        "Base_Count_of_10": cnt_b.astype(int),
        "Improved_Count_of_10": cnt_i.astype(int),
    }).sort_values(["Improved_Count_of_10", "Base_Count_of_10"], ascending=False)
    feat_df.to_csv(CLS_DIR / "darwin_top_features.csv", index=False)

    # 3. Classical ML baselines on all 450 features
    print("[DARWIN] Running 6 classical ML baselines (450 features)...", flush=True)
    for mname, builder in [
        ("BP (MLP)",  lambda sd: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=sd)),
        ("CART",      lambda sd: DecisionTreeClassifier(random_state=sd)),
        ("RandomF",   lambda sd: RandomForestClassifier(n_estimators=150, random_state=sd)),
        ("AdaBoost",  lambda sd: AdaBoostClassifier(n_estimators=80, random_state=sd)),
        ("SVM (RBF)", lambda sd: SVC(kernel="rbf", probability=True, random_state=sd)),
    ]:
        fms, all_yt, all_yp, all_prob = [], [], [], []
        ts = time.perf_counter()
        for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
            Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
            clf = builder(RANDOM_SEED + fi)
            clf.fit(Xtr, y[tr_i])
            yp = clf.predict(Xte)
            ypr = clf.predict_proba(Xte)[:, 1]
            fm = compute_binary_metrics(y[te_i], yp, ypr)
            fms.append(fm)
            fold_rows.append({"Model": mname, "Fold": fi + 1, **fm})
            all_yt.append(y[te_i]); all_yp.append(yp); all_prob.append(ypr)
        el = time.perf_counter() - ts
        oof = compute_binary_metrics(np.concatenate(all_yt), np.concatenate(all_yp), np.concatenate(all_prob))
        s = _summarize(fms)
        rows.append({"Dataset": "UCI DARWIN AD (Real)", "Model": mname, "VariantCode": "baseline", **s,
                     "AvgSelected": 450.0, "TotalTime_s": float(el), "FoldTime_s": float(el / 10.0),
                     "OOF_Accuracy": oof["Accuracy"], "OOF_AUC": oof["AUC"]})
        print(f"  -> {mname:26s} | Acc={s['Accuracy_mean']:.4f} | BalAcc={s['BalancedAcc_mean']:.4f} | MCC={s['MCC_mean']:.4f} | AUC={oof['AUC']:.4f} [{el:.2f}s]", flush=True)

    # ELM baseline
    fms, all_yt, all_yp, all_prob = [], [], [], []
    ts = time.perf_counter()
    for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
        Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
        yp, ypr = _eval_simple_elm(Xtr, y[tr_i], Xte, seed=RANDOM_SEED + fi)
        fm = compute_binary_metrics(y[te_i], yp, ypr)
        fms.append(fm)
        fold_rows.append({"Model": "ELM", "Fold": fi + 1, **fm})
        all_yt.append(y[te_i]); all_yp.append(yp); all_prob.append(ypr)
    el = time.perf_counter() - ts
    oof = compute_binary_metrics(np.concatenate(all_yt), np.concatenate(all_yp), np.concatenate(all_prob))
    s = _summarize(fms)
    rows.append({"Dataset": "UCI DARWIN AD (Real)", "Model": "ELM", "VariantCode": "baseline", **s,
                 "AvgSelected": 450.0, "TotalTime_s": float(el), "FoldTime_s": float(el / 10.0),
                 "OOF_Accuracy": oof["Accuracy"], "OOF_AUC": oof["AUC"]})
    print(f"  -> {'ELM':26s} | Acc={s['Accuracy_mean']:.4f} | BalAcc={s['BalancedAcc_mean']:.4f} | MCC={s['MCC_mean']:.4f} | AUC={oof['AUC']:.4f} [{el:.2f}s]", flush=True)

    pd.DataFrame(rows).to_csv(CLS_DIR / "darwin_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(CLS_DIR / "darwin_fold_scores.csv", index=False)
    with open(CLS_DIR / "darwin_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(cm_store, f, indent=2)
    np.savez_compressed(CLS_DIR / "darwin_roc_curves.npz", **roc_store)

    print(f"[DARWIN] Completed in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
