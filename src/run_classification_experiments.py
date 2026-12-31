"""Run all classification, ablation, kernel-gamma diagnostic, baseline, ROI, and real-data experiments (parallelized)."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import (
    CLS_DIR,
    PAPER_MODALITY_RESULTS,
    PAPER_SOTA_TABLE23,
    RANDOM_SEED,
    ROI_NAMES,
)
from data_generator import (
    generate_synthetic_adni_cohort,
    load_binary_task,
    load_real_breast_cancer,
)
from feature_selection import _fit_minmax_neg1_pos1, run_feature_selection_fold
from kelm import KELMClassifier, rbf_kernel
from metrics_utils import compute_binary_metrics


def _eval_simple_elm(X_tr, y_tr, X_te, seed=42, n_hidden=80):
    rng = np.random.default_rng(seed)
    d = X_tr.shape[1]
    W = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, n_hidden))
    b = rng.normal(0.0, 0.5, size=(1, n_hidden))
    H_tr = np.tanh(X_tr @ W + b)
    H_te = np.tanh(X_te @ W + b)
    T = np.where(y_tr[:, None] == np.array([[0, 1]]), 1.0, -1.0)
    beta = np.linalg.pinv(H_tr.T @ H_tr + 0.05 * np.eye(n_hidden)) @ H_tr.T @ T
    scores = H_te @ beta
    ex = np.exp(np.clip(2.0 * (scores - scores.max(axis=1, keepdims=True)), -30, 30))
    proba = (ex / ex.sum(axis=1, keepdims=True))[:, 1]
    return np.argmax(scores, axis=1), proba


def _summarize_fold_metrics(fold_list):
    keys = ["Accuracy", "BalancedAcc", "Sensitivity", "Specificity", "Precision", "F1", "MCC", "Kappa", "AUC"]
    out = {}
    for k in keys:
        vals = [f[k] for f in fold_list]
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_sd"] = float(np.nanstd(vals, ddof=1))
    return out


def _run_cv_job(args):
    tag, tname, m_label, vname, vlabel, X, y, feat_names, mod_slices, n_splits, pop_size, max_iters, seed = args
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics = []
    all_yt, all_yp, all_prob, masks, convs = [], [], [], [], []
    t0 = time.perf_counter()
    for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
        res = run_feature_selection_fold(
            X[tr_i], y[tr_i], X[te_i], y[te_i],
            variant=vname,
            modality_slices=mod_slices,
            pop_size=pop_size,
            max_iters=max_iters,
            seed=seed + fi * 17,
        )
        m = compute_binary_metrics(res["y_true"], res["y_pred"], res["y_prob"])
        m["n_selected"] = res["n_selected"]
        fold_metrics.append(m)
        all_yt.append(res["y_true"])
        all_yp.append(res["y_pred"])
        all_prob.append(res["y_prob"])
        masks.append(res["selected_mask"])
        convs.append(res["convergence"])
    elapsed = time.perf_counter() - t0
    yt = np.concatenate(all_yt)
    yp = np.concatenate(all_yp)
    prob = np.concatenate(all_prob)
    oof = compute_binary_metrics(yt, yp, prob)
    summary = _summarize_fold_metrics(fold_metrics)
    summary["AvgSelected"] = float(np.mean([m["n_selected"] for m in fold_metrics]))
    summary["TotalTime_s"] = float(elapsed)
    summary["FoldTime_s"] = float(elapsed / n_splits)
    summary["OOF_Accuracy"] = oof["Accuracy"]
    summary["OOF_AUC"] = oof["AUC"]
    return {
        "tag": tag, "Task": tname, "Modality": m_label, "VariantCode": vname, "Model": vlabel,
        "TotalFeatures": X.shape[1], "summary": summary, "fold_metrics": fold_metrics,
        "cm": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
        "fpr": roc_curve(yt, prob)[0], "tpr": roc_curve(yt, prob)[1],
        "mask_sum": np.vstack(masks).sum(axis=0), "feat_names": feat_names,
        "mean_conv": np.mean(convs, axis=0),
    }


def main():
    t_start = time.perf_counter()
    workers = 4
    print("[CLS] Generating biophysically calibrated SYNTHETIC ADNI-matched cohort (N=202, 189 features)...", flush=True)
    df, _ = generate_synthetic_adni_cohort(seed=RANDOM_SEED, save=True)
    print("      Class distribution:", df["Diagnosis"].value_counts().to_dict(), flush=True)

    tasks = [
        ("AD vs. NC", "AD", "NC"),
        ("MCI vs. AD", "AD", "MCI"),   # Positive = AD (51) vs MCI (99)
        ("MCI vs. NC", "MCI", "NC"),  # Positive = MCI (99) vs NC (52)
    ]
    all_mods = [
        ("MRI",), ("PET",), ("CSF",),
        ("MRI", "PET"), ("MRI", "CSF"), ("PET", "CSF"),
        ("MRI", "PET", "CSF"),
    ]

    # 1. KERNEL-GAMMA DIAGNOSTIC
    print("[CLS] 1/5 Kernel-gamma numerical diagnostic...", flush=True)
    diag_rows = []
    for tname, pos, neg in tasks:
        X, y, _, _ = load_binary_task(df, pos, neg, ("MRI", "PET", "CSF"))
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
        configs = [
            ("Literal Eq.5: gamma=1024, C=88", 88.0, 1024.0, "gamma"),
            ("Bandwidth: sigma=1024, C=88",    88.0, 1024.0, "bandwidth"),
            ("Heuristic: gamma=1/d, C=88",     88.0, 1.0 / X.shape[1], "gamma"),
            ("Balanced RBF: gamma=0.01, C=10", 10.0, 0.01, "gamma"),
        ]
        for label, c_val, g_val, mode in configs:
            fms, off_means = [], []
            for tr_i, te_i in skf.split(X, y):
                Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
                clf = KELMClassifier(C=c_val, gamma=g_val, kernel_mode=mode)
                clf.fit(Xtr, y[tr_i])
                fms.append(compute_binary_metrics(y[te_i], clf.predict(Xte), clf.predict_proba(Xte)[:, 1]))
                K = rbf_kernel(Xtr, Xtr, g_val, mode)
                off_means.append(float(np.mean(K[~np.eye(len(K), dtype=bool)])))
            s = _summarize_fold_metrics(fms)
            diag_rows.append({
                "Task": tname, "Setting": label, "Mean_OffDiag_Kernel": float(np.mean(off_means)),
                "Accuracy_mean": s["Accuracy_mean"], "BalancedAcc_mean": s["BalancedAcc_mean"],
                "Specificity_mean": s["Specificity_mean"], "MCC_mean": s["MCC_mean"], "AUC_mean": s["AUC_mean"],
            })
    pd.DataFrame(diag_rows).to_csv(CLS_DIR / "gamma_diagnostic.csv", index=False)

    # 2. BUILD ALL PARALLEL WRAPPER JOBS (Multimodal + Ablation + Real Breast Cancer)
    jobs = []
    for tname, pos, neg in tasks:
        for mods in all_mods:
            m_label = "+".join(mods)
            X, y, fnames, ms = load_binary_task(df, pos, neg, mods)
            is_full = (m_label == "MRI+PET+CSF")
            n_pop, n_it = (14, 18) if is_full else (10, 12)
            for vname, vlabel in [("base", "Base ILHHO-KELM"), ("imp_full", "Improved ILHHO-MK-KELM++")]:
                jobs.append(("mod", tname, m_label, vname, vlabel, X, y, fnames, ms, 10, n_pop, n_it, RANDOM_SEED))

    abl_variants = [
        ("base_hho", "1. HHO + Base KELM"),
        ("base", "2. Paper Base ILHHO-KELM"),
        ("imp_opt", "3. + ILHHO++ (Cosine+QOBL+AdaptLEO)"),
        ("imp_tuned", "4. + LOO-Tuned RBF KELM"),
        ("imp_weighted", "5. + Weighted KELM & Balanced Fit"),
        ("imp_full", "6. + Multi-Kernel MK-W-KELM (Full)"),
    ]
    for tname, pos, neg in tasks:
        X, y, fnames, ms = load_binary_task(df, pos, neg, ("MRI", "PET", "CSF"))
        for vcode, vlabel in abl_variants:
            jobs.append(("abl", tname, "MRI+PET+CSF", vcode, vlabel, X, y, fnames, ms, 10, 14, 18, RANDOM_SEED))

    X_bc, y_bc, bc_names = load_real_breast_cancer()
    for vcode, vlabel in [("base_hho", "HHO-KELM"), ("base", "Base ILHHO-KELM"), ("imp_weighted", "Improved ILHHO-W-KELM++")]:
        jobs.append(("bc", "Breast Cancer", "Real-30F", vcode, vlabel, X_bc, y_bc, bc_names, None, 10, 14, 18, RANDOM_SEED))

    print(f"[CLS] 2/5 Running {len(jobs)} 10-fold CV wrapper jobs across {workers} single-threaded BLAS workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_cv_job, jb) for jb in jobs]
        for i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            if i % 5 == 0 or i == len(jobs):
                print(f"      completed {i}/{len(jobs)} ({res['tag']}:{res['Task']}:{res['Modality']}:{res['VariantCode']}) [{time.perf_counter()-t_start:.1f}s]", flush=True)

    # Collect multimodal, ablation, ROI, CM, ROC, BC
    mod_rows, abl_rows, bc_rows, full_fold_scores = [], [], [], []
    cm_store, roc_store, conv_store, roi_masks = {}, {}, {}, {}

    for r in results:
        if r["tag"] == "mod":
            mod_rows.append({"Task": r["Task"], "Modality": r["Modality"], "Model": r["Model"],
                             "TotalFeatures": r["TotalFeatures"], **r["summary"]})
            if r["Modality"] == "MRI+PET+CSF":
                slug = f"{r['Task'].replace(' ', '_').replace('.', '')}_{r['VariantCode']}"
                cm_store[slug] = r["cm"]
                roc_store[f"{slug}_fpr"] = r["fpr"]
                roc_store[f"{slug}_tpr"] = r["tpr"]
                roc_store[f"{slug}_auc"] = np.array([r["summary"]["OOF_AUC"]])
                conv_store[slug] = r["mean_conv"]
                for fi_idx, fm in enumerate(r["fold_metrics"]):
                    full_fold_scores.append({"Task": r["Task"], "Model": r["Model"], "Fold": fi_idx + 1, **fm})
                if r["Task"] == "AD vs. NC":
                    roi_masks[r["VariantCode"]] = (r["feat_names"], r["mask_sum"])
        elif r["tag"] == "abl":
            abl_rows.append({"Task": r["Task"], "Stage": r["Model"], "VariantCode": r["VariantCode"], **r["summary"]})
        elif r["tag"] == "bc":
            bc_rows.append({"Dataset": "UCI Breast Cancer (Real)", "Model": r["Model"], **r["summary"]})
            if r["VariantCode"] in ("base", "imp_weighted"):
                cm_store[f"BreastCancer_{r['VariantCode']}"] = r["cm"]
                roc_store[f"BreastCancer_{r['VariantCode']}_fpr"] = r["fpr"]
                roc_store[f"BreastCancer_{r['VariantCode']}_tpr"] = r["tpr"]
                roc_store[f"BreastCancer_{r['VariantCode']}_auc"] = np.array([r["summary"]["OOF_AUC"]])

    pd.DataFrame(mod_rows).sort_values(["Task", "TotalFeatures", "Modality", "Model"]).to_csv(CLS_DIR / "modality_comparison_base_vs_improved.csv", index=False)
    pd.DataFrame(abl_rows).sort_values(["Task", "Stage"]).to_csv(CLS_DIR / "ablation_improvements.csv", index=False)

    # ROI frequencies
    fnames_ad, cnt_base = roi_masks["base"]
    _, cnt_imp = roi_masks["imp_full"]
    roi_rows = []
    for idx, fname in enumerate(fnames_ad):
        if fname.startswith("MRI_R"):
            mod, desc = "MRI", ROI_NAMES[int(fname.replace("MRI_R", "")) - 1]
        elif fname.startswith("PET_R"):
            mod, desc = "PET", ROI_NAMES[int(fname.replace("PET_R", "")) - 1]
        else:
            mod, desc = "CSF", fname
        roi_rows.append({"Feature": fname, "Modality": mod, "Region_Name": desc,
                         "Base_Count_of_10": int(cnt_base[idx]), "Improved_Count_of_10": int(cnt_imp[idx])})
    pd.DataFrame(roi_rows).to_csv(CLS_DIR / "roi_selection_ad_nc.csv", index=False)

    # 3. CLASSICAL ML BASELINES
    print("[CLS] 3/5 Classical ML baselines (BP, CART, RandomF, AdaBoost, ELM, SVM)...", flush=True)
    base_rows, timing_rows = [], []
    for tname, pos, neg in tasks:
        X, y, _, _ = load_binary_task(df, pos, neg, ("MRI", "PET", "CSF"))
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
        models = {
            "BP (MLP)": lambda sd: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=sd),
            "CART": lambda sd: DecisionTreeClassifier(random_state=sd),
            "RandomF": lambda sd: RandomForestClassifier(n_estimators=100, random_state=sd),
            "AdaBoost": lambda sd: AdaBoostClassifier(n_estimators=60, random_state=sd),
            "SVM (RBF)": lambda sd: SVC(kernel="rbf", probability=True, random_state=sd),
        }
        for mname, builder in models.items():
            fms = []
            ts = time.perf_counter()
            for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
                Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
                clf = builder(RANDOM_SEED + fi)
                clf.fit(Xtr, y[tr_i])
                fm = compute_binary_metrics(y[te_i], clf.predict(Xte), clf.predict_proba(Xte)[:, 1])
                fms.append(fm)
                full_fold_scores.append({"Task": tname, "Model": mname, "Fold": fi + 1, **fm})
            el = time.perf_counter() - ts
            s = _summarize_fold_metrics(fms)
            base_rows.append({"Task": tname, "Model": mname, **s, "TotalTime_s": float(el)})
            timing_rows.append({"Task": tname, "Model": mname, "Total10Fold_s": float(el), "PerFold_s": float(el / 10.0)})

        fms_elm = []
        ts = time.perf_counter()
        for fi, (tr_i, te_i) in enumerate(skf.split(X, y)):
            Xtr, Xte = _fit_minmax_neg1_pos1(X[tr_i], X[te_i])
            yp, yprob = _eval_simple_elm(Xtr, y[tr_i], Xte, seed=RANDOM_SEED + fi)
            fm = compute_binary_metrics(y[te_i], yp, yprob)
            fms_elm.append(fm)
            full_fold_scores.append({"Task": tname, "Model": "ELM", "Fold": fi + 1, **fm})
        el_elm = time.perf_counter() - ts
        s_elm = _summarize_fold_metrics(fms_elm)
        base_rows.append({"Task": tname, "Model": "ELM", **s_elm, "TotalTime_s": float(el_elm)})
        timing_rows.append({"Task": tname, "Model": "ELM", "Total10Fold_s": float(el_elm), "PerFold_s": float(el_elm / 10.0)})

        for mr in mod_rows:
            if mr["Task"] == tname and mr["Modality"] == "MRI+PET+CSF":
                base_rows.append({"Task": tname, "Model": mr["Model"], **{k: mr[k] for k in s_elm.keys()}, "TotalTime_s": mr["TotalTime_s"]})
                timing_rows.append({"Task": tname, "Model": mr["Model"], "Total10Fold_s": mr["TotalTime_s"], "PerFold_s": mr["FoldTime_s"]})

    pd.DataFrame(base_rows).to_csv(CLS_DIR / "classical_baselines.csv", index=False)
    pd.DataFrame(full_fold_scores).to_csv(CLS_DIR / "baseline_fold_scores.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(CLS_DIR / "timing_comparison.csv", index=False)

    # 4. REAL BREAST CANCER BASELINES
    print("[CLS] 4/5 Real UCI Breast Cancer classical baselines...", flush=True)
    skf_bc = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    for mname, builder in [
        ("RandomF", lambda sd: RandomForestClassifier(n_estimators=100, random_state=sd)),
        ("SVM (RBF)", lambda sd: SVC(kernel="rbf", probability=True, random_state=sd)),
        ("BP (MLP)", lambda sd: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=sd)),
    ]:
        fms = []
        ts = time.perf_counter()
        for fi, (tr_i, te_i) in enumerate(skf_bc.split(X_bc, y_bc)):
            Xtr, Xte = _fit_minmax_neg1_pos1(X_bc[tr_i], X_bc[te_i])
            clf = builder(RANDOM_SEED + fi)
            clf.fit(Xtr, y_bc[tr_i])
            fms.append(compute_binary_metrics(y_bc[te_i], clf.predict(Xte), clf.predict_proba(Xte)[:, 1]))
        el = time.perf_counter() - ts
        bc_rows.append({"Dataset": "UCI Breast Cancer (Real)", "Model": mname, **_summarize_fold_metrics(fms), "AvgSelected": 30.0, "TotalTime_s": float(el)})
    pd.DataFrame(bc_rows).to_csv(CLS_DIR / "real_breast_cancer.csv", index=False)

    # 5. SAVE VERBATIM PAPER TABLES + CM/ROC/CONV
    print("[CLS] 5/5 Saving reference tables, CMs, ROCs, convergence...", flush=True)
    pd.DataFrame([{"Method": m, "Year": y_, "AD_vs_NC": a, "MCI_vs_AD": b, "MCI_vs_NC": c}
                  for (m, y_, a, b, c) in PAPER_SOTA_TABLE23]).to_csv(CLS_DIR / "sota_reference_table23.csv", index=False)

    pm_rows = []
    for metric, tdict in PAPER_MODALITY_RESULTS.items():
        for tname, mdict in tdict.items():
            for mod, (mu, sd) in mdict.items():
                pm_rows.append({"Metric": metric, "Task": tname, "Modality": mod, "Paper_Mean": mu, "Paper_SD": sd})
    pd.DataFrame(pm_rows).to_csv(CLS_DIR / "paper_modality_tables_19_22.csv", index=False)

    with open(CLS_DIR / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(cm_store, f, indent=2)
    np.savez_compressed(CLS_DIR / "roc_curves.npz", **roc_store)
    np.savez_compressed(CLS_DIR / "wrapper_convergence.npz", **conv_store)

    print(f"[CLS] All done in {time.perf_counter() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
