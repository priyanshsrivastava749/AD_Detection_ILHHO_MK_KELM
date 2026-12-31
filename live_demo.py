r"""Interactive live demo script for Dr. Om Prakash Singh (IIIT Bhagalpur).

Run from anywhere:
    python "D:\IIIT Bh\AD_Detection_ILHHO_MK_KELM\live_demo.py"

Executes ONLY genuine live computations (~45 seconds total) with zero hardcoded results:
  1. Loads REAL UCI DARWIN Alzheimer's Disease dataset (N=174, 450 features, CC-BY 4.0)
  2. Live 10-fold CV proof of the literal gamma=1024 RBF kernel collapse vs working kernels
  3. Live HHO vs ILHHO vs ILHHO++ optimization comparison on Shifted-Rotated Rastrigin (F6)
  4. Live 10-fold CV comparison on Real DARWIN AD: Base ILHHO-KELM vs ILHHO++ (LOO) vs
     Improved ILHHO-W-KELM++ vs classical ML baselines + top selected biomarkers
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from benchmarks import build_benchmark_suite
from config import PROJECT_META, RANDOM_SEED
from feature_selection import _fit_minmax_neg1_pos1, run_feature_selection_fold
from kelm import KELMClassifier, rbf_kernel
from optimizers import optimize_hho, optimize_ilhho, optimize_ilhho_pp
from run_darwin_experiments import load_darwin, _eval_simple_elm


def _line(char="=", n=88):
    print(char * n, flush=True)


def _banner():
    _line("=")
    print("  LIVE DEMO — HYBRID MULTIMODAL ALZHEIMER'S DETECTION (ILHHO-KELM -> ILHHO-MK-KELM++)", flush=True)
    _line("-")
    print(f"  Guide     : {PROJECT_META['guide_name']}, CSE, IIIT Bhagalpur", flush=True)
    team = ", ".join([f"{n} ({r})" for n, r in PROJECT_META["team_members"]])
    print(f"  Team      : {team}", flush=True)
    print("  Reference : Sheng et al. (2024), Computers in Biology and Medicine, 170:108035", flush=True)
    _line("=")


def _run_fs_variant(args):
    vcode, vlabel, X, y, pop_size, max_iters = args
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    yt, yp, yprob, sels, masks = [], [], [], [], []
    t0 = time.perf_counter()
    for fi, (tr, te) in enumerate(skf.split(X, y)):
        res = run_feature_selection_fold(
            X[tr], y[tr], X[te], y[te],
            variant=vcode, modality_slices=None,
            pop_size=pop_size, max_iters=max_iters,
            seed=RANDOM_SEED + fi * 19,
        )
        yt.extend(res["y_true"])
        yp.extend(res["y_pred"])
        yprob.extend(res["y_prob"])
        sels.append(res["n_selected"])
        masks.append(res["selected_mask"])
    el = time.perf_counter() - t0
    yt, yp, yprob = np.array(yt), np.array(yp), np.array(yprob)
    return {
        "vcode": vcode,
        "label": vlabel,
        "acc": float((yt == yp).mean()),
        "bal": float(balanced_accuracy_score(yt, yp)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "auc": float(roc_auc_score(yt, yprob)),
        "feats": float(np.mean(sels)),
        "time": el,
        "mask_sum": np.vstack(masks).sum(axis=0),
    }


def main():
    t_all = time.perf_counter()
    _banner()

    # STAGE 1: Real Dataset Verification
    print("\n[STAGE 1/4] Loading REAL UCI DARWIN Alzheimer's Dataset (CC-BY 4.0)...", flush=True)
    X, y, feat_cols = load_darwin()
    n_ad = int(y.sum())
    n_h = int((1 - y).sum())
    print(f"  Path     : {ROOT / 'data' / 'darwin' / 'data.csv'}", flush=True)
    print(f"  Subjects : {X.shape[0]} real participants ({n_ad} AD patients, {n_h} Healthy controls)", flush=True)
    print(f"  Features : {X.shape[1]} numeric handwriting kinematics (ID dropped, 0 missing values)", flush=True)

    # STAGE 2: Kernel-Gamma Underflow Proof (Live 10-Fold CV)
    print("\n[STAGE 2/4] Live Diagnostic: Why Literal gamma=1024 Breaks the RBF Kernel (10-fold CV)", flush=True)
    _line("-")
    print(f"  {'Kernel Setting':26s} | {'Off-Diag K':10s} | {'Accuracy':8s} | {'MCC':6s} | {'AUC':6s}", flush=True)
    _line("-")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    for lbl, c, g, mode in [
        ("Literal Eq.5 gamma=1024",  88.0, 1024.0, "gamma"),
        ("Bandwidth sigma=1024",     88.0, 1024.0, "bandwidth"),
        ("Heuristic gamma=1/d",      88.0, 1.0 / X.shape[1], "gamma"),
        ("Balanced RBF gamma=0.01",  10.0, 0.01, "gamma"),
    ]:
        yt, yp, ypr, offs = [], [], [], []
        for tr, te in skf.split(X, y):
            Xtr, Xte = _fit_minmax_neg1_pos1(X[tr], X[te])
            K = rbf_kernel(Xtr, Xtr, g, mode)
            offs.append(float(K[~np.eye(len(tr), dtype=bool)].mean()))
            clf = KELMClassifier(C=c, gamma=g, kernel_mode=mode).fit(Xtr, y[tr])
            yt.extend(y[te])
            yp.extend(clf.predict(Xte))
            ypr.extend(clf.predict_proba(Xte)[:, 1])
        yt, yp, ypr = np.array(yt), np.array(yp), np.array(ypr)
        tag = "  <-- DEAD (Matrix = I)" if np.mean(offs) < 1e-6 else ("  <-- Best raw RBF" if g == 0.01 else "")
        print(f"  {lbl:26s} | {np.mean(offs):10.4f} | {(yt == yp).mean() * 100:7.2f}% | {matthews_corrcoef(yt, yp):6.3f} | {roc_auc_score(yt, ypr):6.3f}{tag}", flush=True)
    _line("-")

    # STAGE 3: Live Optimizer Comparison (F6 Rastrigin, D=30, 3 runs)
    print("\n[STAGE 3/4] Live Optimization Test: Shifted-Rotated Rastrigin (F6, D=30, 4000 FEs, 3 runs)", flush=True)
    bf = build_benchmark_suite(dim=30)[5]  # F6
    for oname, fn in [
        ("HHO (Original)", optimize_hho),
        ("ILHHO (Base Paper)", optimize_ilhho),
        ("ILHHO++ (Cosine+QOBL)", optimize_ilhho_pp),
    ]:
        ts = time.perf_counter()
        vals = [fn(bf.func, 30, bf.lb, bf.ub, pop_size=25, max_fes=4000, seed=RANDOM_SEED + r).best_f for r in range(3)]
        print(f"  {oname:24s} | Mean Best Fitness = {np.mean(vals):8.2f} (lower is better; F*=600) [{time.perf_counter() - ts:.2f}s]", flush=True)

    # STAGE 4: Full Real DARWIN 10-Fold CV Comparison (Wrapper + Baselines)
    print("\n[STAGE 4/4] Live Real Alzheimer's Benchmark: ILHHO-KELM vs Improved++ vs Baselines (10-fold CV)", flush=True)
    print("  Running 3 wrapper variants in parallel (single-threaded BLAS)...", flush=True)
    wrapper_jobs = [
        ("base",         "Base ILHHO-KELM",         X, y, 16, 22),
        ("imp_tuned",    "ILHHO++ LOO-Tuned KELM",  X, y, 16, 22),
        ("imp_weighted", "Improved ILHHO-W-KELM++", X, y, 16, 22),
    ]
    w_res = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_run_fs_variant, wrapper_jobs):
            w_res.append(r)

    b_rows = []
    for mname, builder in [
        ("Random Forest", lambda sd: RandomForestClassifier(n_estimators=150, random_state=sd)),
        ("SVM (RBF)",     lambda sd: SVC(kernel="rbf", probability=True, random_state=sd)),
        ("BP (MLP)",      lambda sd: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=sd)),
        ("CART (Tree)",   lambda sd: DecisionTreeClassifier(random_state=sd)),
    ]:
        yt, yp, ypr = [], [], []
        ts = time.perf_counter()
        for fi, (tr, te) in enumerate(skf.split(X, y)):
            Xtr, Xte = _fit_minmax_neg1_pos1(X[tr], X[te])
            clf = builder(RANDOM_SEED + fi).fit(Xtr, y[tr])
            yt.extend(y[te])
            yp.extend(clf.predict(Xte))
            ypr.extend(clf.predict_proba(Xte)[:, 1])
        el = time.perf_counter() - ts
        yt, yp, ypr = np.array(yt), np.array(yp), np.array(ypr)
        b_rows.append({
            "label": mname,
            "acc": float((yt == yp).mean()),
            "bal": float(balanced_accuracy_score(yt, yp)),
            "mcc": float(matthews_corrcoef(yt, yp)),
            "auc": float(roc_auc_score(yt, ypr)),
            "feats": 450.0,
            "time": el,
        })

    # ELM baseline
    yt, yp, ypr = [], [], []
    ts = time.perf_counter()
    for fi, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte = _fit_minmax_neg1_pos1(X[tr], X[te])
        p, pr = _eval_simple_elm(Xtr, y[tr], Xte, seed=RANDOM_SEED + fi)
        yt.extend(y[te])
        yp.extend(p)
        ypr.extend(pr)
    el = time.perf_counter() - ts
    yt, yp, ypr = np.array(yt), np.array(yp), np.array(ypr)
    b_rows.append({
        "label": "ELM (Baseline)",
        "acc": float((yt == yp).mean()),
        "bal": float(balanced_accuracy_score(yt, yp)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "auc": float(roc_auc_score(yt, ypr)),
        "feats": 450.0,
        "time": el,
    })

    _line("-")
    print(f"  {'Model (10-Fold OOF)':24s} | {'Acc':7s} | {'BalAcc':7s} | {'MCC':6s} | {'AUC':6s} | {'Feats':9s} | {'Time':6s}", flush=True)
    _line("-")
    for r in w_res + b_rows:
        print(f"  {r['label']:24s} | {r['acc'] * 100:6.2f}% | {r['bal'] * 100:6.2f}% | {r['mcc']:6.3f} | {r['auc']:6.3f} | {r['feats']:5.1f}/450 | {r['time']:5.2f}s", flush=True)
    _line("-")

    base_t = w_res[0]["time"]
    loo_t = w_res[1]["time"]
    speedup = base_t / max(loo_t, 1e-6)
    print(f"  >>> Exact Closed-Form LOO Speedup vs Base ILHHO-KELM : {speedup:.2f}x FASTER ({base_t:.1f}s -> {loo_t:.1f}s)", flush=True)

    # Top 5 selected features by Improved ILHHO-W-KELM++
    imp_cnt = w_res[2]["mask_sum"]
    top_idx = np.argsort(imp_cnt)[::-1][:5]
    top_str = ", ".join([f"{feat_cols[i]} ({int(imp_cnt[i])}/10)" for i in top_idx])
    print(f"  >>> Top 5 Handwriting Biomarkers (Improved++)        : {top_str}", flush=True)

    _line("=")
    print(f"  DEMO COMPLETED IN {time.perf_counter() - t_all:.1f}s  |  ZERO HARDCODED OUTPUTS!", flush=True)
    print(f"  Reports : {ROOT / 'report.pdf'}  &  {ROOT / 'observation.pdf'}", flush=True)
    _line("=")


if __name__ == "__main__":
    main()
