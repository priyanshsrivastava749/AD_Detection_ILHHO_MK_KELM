"""Run CEC2014-style continuous optimization benchmarks (12 functions, 10 algorithms, parallelized)."""

from concurrent.futures import ProcessPoolExecutor
import json
import time
import numpy as np
import pandas as pd

from benchmarks import build_benchmark_suite
from config import OPT_DIR, RANDOM_SEED
from metrics_utils import friedman_ranks, wilcoxon_compare
from optimizers import OPTIMIZERS

ALG_NAMES = ["HHO", "IHHO", "LHHO", "ILHHO", "ILHHO++", "PSO", "GWO", "WOA", "SCA", "MFO"]


def _eval_one_function(args):
    fi, dim, pop_size, max_fes, n_runs = args
    bf = build_benchmark_suite(dim=dim)[fi]
    vals = np.zeros((len(ALG_NAMES), n_runs), dtype=float)
    times = np.zeros((len(ALG_NAMES), n_runs), dtype=float)
    mean_conv = {}
    balance_sub = {}
    for ai, aname in enumerate(ALG_NAMES):
        opt_fn = OPTIMIZERS[aname]
        convs = []
        for r in range(n_runs):
            seed = RANDOM_SEED + fi * 1000 + ai * 100 + r
            ts = time.perf_counter()
            res = opt_fn(bf.func, dim, bf.lb, bf.ub, pop_size=pop_size, max_fes=max_fes, seed=seed)
            times[ai, r] = time.perf_counter() - ts
            vals[ai, r] = res.best_f
            c = np.asarray(res.convergence, dtype=float)
            grid = np.linspace(0, len(c) - 1, 100)
            convs.append(np.interp(grid, np.arange(len(c)), c))
            if r == 0 and bf.code in ("F2", "F4", "F10") and aname in ("HHO", "ILHHO", "ILHHO++"):
                balance_sub[f"{bf.code}_{aname}"] = {
                    "diversity": [float(v) for v in res.diversity],
                    "exploration_pct": [float(v) for v in res.exploration_pct],
                    "exploitation_pct": [float(v) for v in res.exploitation_pct],
                }
        mean_conv[f"{bf.code}_{aname}"] = np.mean(convs, axis=0)
    return fi, bf.code, bf.name, bf.category, bf.f_star, vals, times, mean_conv, balance_sub


def _eval_sens_pop(args):
    code, dim, psize, n_runs = args
    bf = [b for b in build_benchmark_suite(dim) if b.code == code][0]
    rows = []
    for aname in ("HHO", "ILHHO", "ILHHO++"):
        vals = [
            OPTIMIZERS[aname](bf.func, dim, bf.lb, bf.ub, pop_size=psize, max_fes=5000, seed=RANDOM_SEED + 700 + r).best_f
            for r in range(n_runs)
        ]
        rows.append({"Function": code, "PopSize": psize, "Algorithm": aname,
                     "Mean": float(np.mean(vals)), "SD": float(np.std(vals, ddof=1))})
    return rows


def _eval_sens_fe(args):
    code, dim, fes, n_runs = args
    bf = [b for b in build_benchmark_suite(dim) if b.code == code][0]
    rows = []
    for aname in ("HHO", "ILHHO", "ILHHO++"):
        vals = [
            OPTIMIZERS[aname](bf.func, dim, bf.lb, bf.ub, pop_size=25, max_fes=fes, seed=RANDOM_SEED + 900 + r).best_f
            for r in range(n_runs)
        ]
        rows.append({"Function": code, "MaxFEs": fes, "Algorithm": aname,
                     "Mean": float(np.mean(vals)), "SD": float(np.std(vals, ddof=1))})
    return rows


def main():
    dim = 30
    pop_size = 25
    max_fes = 6000
    n_runs = 15
    workers = 8

    suite = build_benchmark_suite(dim=dim)
    print(f"[OPT] Parallel ({workers}w): {len(suite)} funcs x {len(ALG_NAMES)} algs x {n_runs} runs (D={dim}, FEs={max_fes})", flush=True)
    t0 = time.perf_counter()

    raw_vals = np.zeros((len(suite), len(ALG_NAMES), n_runs), dtype=float)
    raw_times = np.zeros((len(suite), len(ALG_NAMES), n_runs), dtype=float)
    mean_conv = {}
    balance_data = {}
    meta = [None] * len(suite)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = [(fi, dim, pop_size, max_fes, n_runs) for fi in range(len(suite))]
        for fi, code, name, cat, fstar, vals, times, mc, bal in ex.map(_eval_one_function, jobs):
            raw_vals[fi] = vals
            raw_times[fi] = times
            meta[fi] = (code, name, cat, fstar)
            mean_conv.update(mc)
            balance_data.update(bal)
            print(f"  -> finished {code} ({name})", flush=True)

    rows_ms = []
    for fi, (code, name, cat, fstar) in enumerate(meta):
        row = {"Function": code, "Name": name, "Category": cat, "F_star": fstar}
        for ai, aname in enumerate(ALG_NAMES):
            vals = raw_vals[fi, ai]
            row[f"{aname}_mean"] = float(np.mean(vals))
            row[f"{aname}_sd"] = float(np.std(vals, ddof=1))
        rows_ms.append(row)
    pd.DataFrame(rows_ms).to_csv(OPT_DIR / "mean_sd_table.csv", index=False)

    rows_t = []
    for ai, aname in enumerate(ALG_NAMES):
        rows_t.append({
            "Algorithm": aname,
            "Mean_Run_Time_s": float(np.mean(raw_times[:, ai, :])),
            "SD_Run_Time_s": float(np.std(raw_times[:, ai, :])),
            "Total_Suite_Time_s": float(np.sum(raw_times[:, ai, :])),
        })
    pd.DataFrame(rows_t).to_csv(OPT_DIR / "opt_timing.csv", index=False)

    mean_mat = np.mean(raw_vals, axis=2)

    def save_group_rank(group_algs, filename):
        idxs = [ALG_NAMES.index(a) for a in group_algs]
        avg_r, stat, p = friedman_ranks(mean_mat[:, idxs], minimize=True)
        order = np.argsort(avg_r)
        out = [
            {
                "Algorithm": group_algs[oi],
                "Avg_Friedman_Rank": float(avg_r[oi]),
                "Final_Rank": int(rank_pos),
                "Friedman_Chi2": stat,
                "Friedman_p": p,
            }
            for rank_pos, oi in enumerate(order, start=1)
        ]
        pd.DataFrame(out).to_csv(OPT_DIR / filename, index=False)

    save_group_rank(ALG_NAMES, "friedman_overall.csv")
    save_group_rank(["HHO", "IHHO", "LHHO", "ILHHO", "ILHHO++"], "friedman_ablation.csv")
    save_group_rank(["ILHHO++", "ILHHO", "PSO", "GWO", "WOA", "SCA", "MFO"], "friedman_classical.csv")

    for ref_name, fname in [("ILHHO", "wilcoxon_vs_ilhho.csv"), ("ILHHO++", "wilcoxon_vs_ilhho_pp.csv")]:
        ref_i = ALG_NAMES.index(ref_name)
        w_rows = []
        summary = {a: {"+": 0, "=": 0, "-": 0} for a in ALG_NAMES if a != ref_name}
        for fi, (code, _, _, _) in enumerate(meta):
            row = {"Function": code}
            for ai, aname in enumerate(ALG_NAMES):
                if aname == ref_name:
                    continue
                p, sym = wilcoxon_compare(raw_vals[fi, ref_i], raw_vals[fi, ai])
                row[f"{aname}_p"] = p
                row[f"{aname}_sym"] = sym
                summary[aname][sym] += 1
            w_rows.append(row)
        pd.DataFrame(w_rows).to_csv(OPT_DIR / fname, index=False)
        pd.DataFrame([
            {"Competitor": k, "Win(+)": v["+"], "Tie(=)": v["="], "Loss(-)": v["-"]}
            for k, v in summary.items()
        ]).to_csv(OPT_DIR / fname.replace(".csv", "_summary.csv"), index=False)

    np.savez_compressed(OPT_DIR / "convergence_curves.npz", **mean_conv)
    with open(OPT_DIR / "balance_diversity.json", "w", encoding="utf-8") as f:
        json.dump(balance_data, f, indent=2)

    print("[OPT] Running sensitivity sweeps (pop size & max FEs)...", flush=True)
    sens_codes = ("F3", "F5", "F10", "F11")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pop_rows = [r for sub in ex.map(_eval_sens_pop, [(c, dim, p, 8) for c in sens_codes for p in (10, 20, 40, 60)]) for r in sub]
        fe_rows = [r for sub in ex.map(_eval_sens_fe, [(c, dim, f, 8) for c in sens_codes for f in (2500, 5000, 7500, 10000)]) for r in sub]

    pd.DataFrame(pop_rows).to_csv(OPT_DIR / "sensitivity_pop_size.csv", index=False)
    pd.DataFrame(fe_rows).to_csv(OPT_DIR / "sensitivity_max_fes.csv", index=False)

    print(f"[OPT] Done in {time.perf_counter() - t0:.1f}s! Results saved to {OPT_DIR}", flush=True)
    print(pd.read_csv(OPT_DIR / "friedman_overall.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
