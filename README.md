# Multimodal Alzheimer's Disease Detection — ILHHO-KELM & ILHHO-MK-KELM++

- **Reference Paper:** J. Sheng, Q. Zhang, Q. Zhang, L. Wang, Z. Yang, Y. Xin, B. Wang, *"A hybrid multimodal machine learning model for Detecting Alzheimer's disease,"* **Computers in Biology and Medicine**, 170 (2024) 108035 (`doi:10.1016/j.compbiomed.2024.108035`).
- **Guide:** Dr. Om Prakash Singh, Assistant Professor, Department of CSE, IIIT Bhagalpur
- **Submitted By:**
  - Priyansh Kumar (`23105108036`)
  - Shaili Sugandha (`23105108053`)
  - Ruchi Kumari (`23105108047`)
  - Neha Kumari (`24105108906`)
  - Rajneesh Raj (`23105108033`)

## Folder Structure

```text
D:\IIIT Bh\AD_Detection_ILHHO_MK_KELM\
├── README.md
├── live_demo.py                           # Single-command live demo script (DARWIN + gamma proof + optimizer + CV)
├── report.pdf                             # Complete 16-chapter B.Tech Internship Project Report (fjyj.pdf style)
├── observation.pdf                        # Complete 15-page Observation Report & Matrices (observation.pdf style)
├── data/
│   ├── darwin/data.csv                    # REAL UCI DARWIN Alzheimer's Disease dataset (N=174, 450 features, CC-BY 4.0)
│   ├── adni_synthetic_202.csv             # SYNTHETIC ADNI-matched cohort (N=202, 189 features; NOT real patient data)
│   └── roi_metadata.csv                   # All 93 brain ROI labels from Sheng et al. (2024) Table 18
├── src/
│   ├── config.py                          # Config, metadata, ROI names, verbatim paper tables (17, 19–23)
│   ├── benchmarks.py                      # 12 shifted & rotated CEC2014-style test functions (F1–F12)
│   ├── data_generator.py                  # Synthetic ADNI cohort + real UCI Breast Cancer + real ADNI CSV loader
│   ├── kelm.py                            # Base KELM, Weighted KELM (W-KELM), Multi-Kernel KELM (MK-KELM), exact LOO
│   ├── optimizers.py                      # HHO, IHHO, LHHO, ILHHO (base), ILHHO++ (improved), PSO, GWO, WOA, SCA, MFO
│   ├── feature_selection.py               # Leakage-free fold-level wrappers (all 6 ablation stages)
│   ├── metrics_utils.py                   # Accuracy, BalAcc, Sens, Spec, Prec, F1, MCC, Kappa, AUC, Wilcoxon, Friedman
│   ├── run_optimization_experiments.py    # Optimization benchmarks, ablations, diversity & sensitivity (parallel)
│   ├── run_classification_experiments.py  # Multimodal tasks, kernel diagnostic, ablation, baselines, Breast Cancer
│   ├── run_darwin_experiments.py          # REAL UCI DARWIN Alzheimer's benchmark (N=174, 450 features)
│   ├── generate_plots.py                  # Generates 13 publication-grade 300-DPI PNG figures
│   ├── build_observation_pdf.py           # Compiles observation.pdf dynamically from live CSV/JSON/PNG outputs
│   └── build_report_pdf.py                # Compiles 16-chapter B.Tech Internship Project Report (report.pdf)
└── results/
    ├── optimization/                      # Mean±SD, Friedman ranks, Wilcoxon p-values, convergence, balance, sensitivity
    ├── classification/                    # Modality matrix, ablation, kernel-γ diagnostic, baselines, CMs, ROC, ROIs, timings
    └── figures/                           # fig01_architecture.png .. fig13_darwin_real.png
```

## Key Findings & Our 4 Improvements (`ILHHO-MK-KELM++`)

1. **Kernel-γ Ambiguity Diagnosed:** Literal `γ = 1024` in `exp(-γ ||x - y||²)` underflows off-diagonal Gram entries to `0` on normalized 189-D features. We document this empirically against MATLAB's bandwidth convention `exp(-||x - y||² / σ)` (`σ = 1024`).
2. **E1 — Adaptive `ILHHO++`:** Cosine-perturbed escape energy, stagnation-aware adaptive LEO trigger, and elite-guided Quasi-Opposition-Based Learning (QOBL).
3. **E2 — Exact Closed-Form LOO Tuning & Hybrid Transfer:** Replaces hard-coded `(C, σ)` with exact closed-form leave-one-out tuning (`T_LOO = T - α / diag(A⁻¹)`) and hybrid sigmoid+V-shaped transfer for sparser subsets.
4. **E3 — Class-Weighted KELM & Balanced Fitness:** Mitigates majority-class bias on imbalanced pairs (`MCI = 99` vs `AD = 51` / `NC = 52`).
5. **E4 — Modality-Balanced Multi-Kernel KELM (`MK-W-KELM`):** Normalizes separate RBF kernels for MRI (93), PET (93), and CSF (3) so CSF biomarkers are not drowned out in Euclidean distance.

## How to Reproduce (on D: Drive)

```powershell
$env:TEMP = 'D:\IIIT Bh\AD_Detection_ILHHO_MK_KELM\.tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = $env:TEMP
Set-Location 'D:\IIIT Bh\AD_Detection_ILHHO_MK_KELM'

# Quick live demo (~45 seconds, real UCI DARWIN dataset, zero hardcoded outputs)
python -u live_demo.py

# Full reproduction pipeline
Set-Location 'D:\IIIT Bh\AD_Detection_ILHHO_MK_KELM\src'

python -u run_optimization_experiments.py
python -u run_classification_experiments.py
python -u run_darwin_experiments.py
python -u generate_plots.py
python -u build_observation_pdf.py
python -u build_report_pdf.py
```

## Drop-In Real ADNI Compatibility

The original ADNI cohort requires registration and a Data Usage Agreement (`adni.loni.usc.edu`). Once authorized extracted feature CSVs are available (`Diagnosis`, `MRI_R1`..`MRI_R93`, `PET_R1`..`PET_R93`, `CSF_Abeta42`, `CSF_t_tau`, `CSF_p_tau`), use `data_generator.load_custom_adni_csv(path)` to regenerate all matrices on real ADNI data without modifying any algorithm code.
