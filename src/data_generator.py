"""Dataset generation & loaders.

IMPORTANT DISCLOSURE:
The original ADNI neuroimaging dataset (adni.loni.usc.edu) requires registration
and a Data Usage Agreement (DUA), and is NOT bundled with Sheng et al. (2024).
This module provides:
  1. A biophysically calibrated SYNTHETIC ADNI-matched cohort (N=202: 51 AD, 99 MCI,
     52 NC; 93 MRI ROIs + 93 PET ROIs + 3 CSF biomarkers = 189 features) modeled on
     Table 17 demographics and Section 6.3 AD-vulnerable regions — explicitly tagged
     as SYNTHETIC for reproducible offline benchmarking.
  2. Real built-in medical tabular dataset: Breast Cancer Wisconsin (Diagnostic)
     from scikit-learn (N=569, 30 features, real patient data).
  3. An optional CSV loader `load_custom_adni_csv(path)` so real ADNI features can
     be dropped in later with zero code changes.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from config import CSF_NAMES, DATA_DIR, PAPER_DEMOGRAPHICS, RANDOM_SEED, ROI_NAMES


def _make_toeplitz_corr(n: int, rho: float = 0.28) -> np.ndarray:
    idx = np.arange(n)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def generate_synthetic_adni_cohort(
    seed: int = RANDOM_SEED,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[int]]]:
    """Generate a challenging, realistic SYNTHETIC ADNI-matched cohort (N=202, 189 features).

    Reflects:
      - Exact class counts: AD=51, MCI=99, NC=52 (total 202)
      - Table 17 demographic distributions (Age, MMSE, Education, CDR)
      - Correlated background GM/PET variance across 93 ROIs (so feature selection matters!)
      - AD-vulnerable structural MRI atrophy (strongest in R69, R30, R80, R17, R78, R76, R83, R64, R68, R48, R46, R22)
      - Complementary PET hypometabolism (strongest in R44, R41, R68, R88, R26, R64, R18, R87, R7, R23, R49, R74)
      - Ventricular enlargement (R3, R8 increase in AD)
      - 3 CSF biomarkers: A_beta42 (lower in AD), t-tau & p-tau (higher in AD) with realistic overlap
      - Realistic non-linear interactions + inter-subject noise so MCI vs AD and MCI vs NC remain genuinely challenging
    """
    rng = np.random.default_rng(seed)

    labels = (["AD"] * 51) + (["MCI"] * 99) + (["NC"] * 52)
    n_total = len(labels)
    y_stage = np.array([1.0] * 51 + [0.46] * 99 + [0.0] * 52, dtype=float)
    # Add individual biological heterogeneity within stages (realistic overlap)
    severity = np.clip(y_stage + rng.normal(0.0, 0.24, size=n_total), -0.35, 1.45)

    # Correlated covariance across 93 ROIs (block + spatial correlation)
    cov_mri = _make_toeplitz_corr(93, rho=0.35)
    cov_pet = _make_toeplitz_corr(93, rho=0.30)
    chol_mri = np.linalg.cholesky(cov_mri)
    chol_pet = np.linalg.cholesky(cov_pet)

    # Base MRI GM volume (arbitrary normalized units ~ 4000-14000 mm^3 scale before normalization)
    base_mri_mu = rng.uniform(5500.0, 12500.0, size=93)
    base_mri_sd = base_mri_mu * rng.uniform(0.11, 0.16, size=93)
    # Shared global brain size confounder (makes naive un-selected features noisier)
    icv = rng.normal(0.0, 1.0, size=(n_total, 1))
    mri_raw = rng.normal(size=(n_total, 93)) @ chol_mri.T
    mri = base_mri_mu + base_mri_sd * (0.45 * icv + 0.89 * mri_raw)

    # MRI disease effects (0-based indices = ROI# - 1)
    mri_effects = {
        68: -1.65,  # R69 hippocampal formation left
        29: -1.60,  # R30 hippocampal formation right
        79: -1.35,  # R80 middle temporal gyrus right
        63: -1.20,  # R64 entorhinal cortex left
        67: -1.10,  # R68 entorhinal cortex right
        16: -1.05,  # R17 parahippocampal gyrus left
        77: -1.00,  # R78 parahippocampal gyrus right
        75: -0.95,  # R76 amygdala left
        82: -0.90,  # R83 amygdala right
        47: -0.82,  # R48 middle temporal gyrus left
        45: -0.78,  # R46 uncus left
        21: -0.75,  # R22 uncus right
        57: -0.72,  # R58 perirhinal cortex right
        60: -0.70,  # R61 perirhinal cortex left
        18: -0.60,  # R19 temporal pole right
        62: -0.58,  # R63 temporal pole left
        2:  +0.90,  # R3 lateral ventricle left (enlarges in AD)
        7:  +0.88,  # R8 lateral ventricle right (enlarges in AD)
    }
    # Small subtle background atrophy on remaining ROIs (prevents zero-effect triviality)
    for j in range(93):
        eff = mri_effects.get(j, rng.uniform(-0.18, 0.08))
        mri[:, j] += base_mri_sd[j] * eff * severity

    # Base PET average intensity (FDG-PET SUVR scale ~ 0.9 - 1.4)
    base_pet_mu = rng.uniform(1.02, 1.32, size=93)
    base_pet_sd = rng.uniform(0.08, 0.13, size=93)
    pet_global = rng.normal(0.0, 1.0, size=(n_total, 1))
    pet_raw = rng.normal(size=(n_total, 93)) @ chol_pet.T
    pet_sev = np.clip(y_stage + rng.normal(0.0, 0.27, size=n_total), -0.35, 1.45)
    pet = base_pet_mu + base_pet_sd * (0.40 * pet_global + 0.92 * pet_raw)

    pet_effects = {
        43: -1.55,  # R44 supramarginal gyrus right
        40: -1.52,  # R41 precuneus left
        67: -1.48,  # R68 entorhinal cortex right
        87: -1.35,  # R88 medial occipitotemporal gyrus right
        25: -1.10,  # R26 precuneus right
        63: -1.05,  # R64 entorhinal cortex left
        17: -0.95,  # R18 angular gyrus right
        86: -0.92,  # R87 angular gyrus left
        6:  -0.85,  # R7 cingulate region right
        22: -0.82,  # R23 cingulate region left
        48: -0.75,  # R49 lingual gyrus left
        73: -0.72,  # R74 lingual gyrus right
        33: -0.68,  # R34 supramarginal gyrus left
        76: -0.65,  # R77 medial occipitotemporal gyrus left
        83: -0.58,  # R84 inferior temporal gyrus right
        61: -0.56,  # R62 inferior temporal gyrus left
    }
    for j in range(93):
        eff = pet_effects.get(j, rng.uniform(-0.16, 0.08))
        pet[:, j] += base_pet_sd[j] * eff * pet_sev

    # Nonlinear complementary cross-modal signal (helps explain why MRI+PET beats single modality)
    hidden_state = rng.normal(0.0, 1.0, size=n_total)
    # Orthogonal vascular/age confounder affecting MRI & PET differently
    mri[:, 68] += base_mri_sd[68] * 0.55 * hidden_state
    pet[:, 43] -= base_pet_sd[43] * 0.55 * hidden_state

    # CSF biomarkers (clinically realistic ADNI pg/mL ranges, notable overlap for MCI!)
    csf_sev = np.clip(y_stage + rng.normal(0.0, 0.32, size=n_total), -0.4, 1.5)
    # Abeta42 drops in AD (~140 pg/mL AD, ~175 MCI, ~215 NC)
    abeta42 = 218.0 - 76.0 * csf_sev + rng.normal(0.0, 29.0, size=n_total)
    # t-tau rises in AD (~122 pg/mL AD, ~92 MCI, ~68 NC)
    t_tau = 68.0 + 54.0 * csf_sev + rng.normal(0.0, 26.0, size=n_total)
    # p-tau rises in AD (~41 pg/mL AD, ~32 MCI, ~23 NC)
    p_tau = 23.0 + 18.0 * csf_sev + rng.normal(0.0, 11.0, size=n_total)
    csf = np.column_stack([
        np.clip(abeta42, 60.0, 350.0),
        np.clip(t_tau, 25.0, 260.0),
        np.clip(p_tau, 8.0, 110.0),
    ])

    # Subject-level heavy-noise outliers (mirrors real-world MRI/PET acquisition variance)
    noisy_idx = rng.choice(n_total, size=14, replace=False)
    mri[noisy_idx] += rng.normal(0.0, 0.9, size=(14, 93)) * base_mri_sd
    pet[noisy_idx] += rng.normal(0.0, 0.9, size=(14, 93)) * base_pet_sd

    # Demographics matching Paper Table 17 (NOT used as features, only metadata)
    ages, mmses, edus, cdrs = [], [], [], []
    for lbl in labels:
        d = PAPER_DEMOGRAPHICS[lbl]
        ages.append(round(float(rng.normal(*d["age"])), 1))
        mmses.append(int(np.clip(round(rng.normal(*d["mmse"])), 15, 30)))
        edus.append(int(np.clip(round(rng.normal(*d["edu"])), 6, 22)))
        cdrs.append(0.5 if d["cdr"][1] == 0.0 and lbl == "MCI"
                    else 0.0 if lbl == "NC"
                    else float(np.clip(round(rng.normal(*d["cdr"]) * 2) / 2, 0.5, 2.0)))

    # Shuffle deterministically
    order = rng.permutation(n_total)
    mri_cols = [f"MRI_R{i+1}" for i in range(93)]
    pet_cols = [f"PET_R{i+1}" for i in range(93)]

    df = pd.DataFrame({
        "SubjectID": [f"SYN_ADNI_{k+1:03d}" for k in range(n_total)],
        "Diagnosis": [labels[i] for i in order],
        "Age": [ages[i] for i in order],
        "MMSE": [mmses[i] for i in order],
        "Education": [edus[i] for i in order],
        "CDR": [cdrs[i] for i in order],
    })
    feat_df = pd.DataFrame(
        np.hstack([mri[order], pet[order], csf[order]]),
        columns=mri_cols + pet_cols + CSF_NAMES,
    )
    df = pd.concat([df, feat_df], axis=1)

    modality_indices = {
        "MRI": list(range(0, 93)),
        "PET": list(range(93, 186)),
        "CSF": list(range(186, 189)),
    }

    if save:
        df.to_csv(DATA_DIR / "adni_synthetic_202.csv", index=False)
        roi_df = pd.DataFrame({
            "ROI_ID": [f"R{i+1}" for i in range(93)],
            "Brain_Region": ROI_NAMES,
            "MRI_Effect_SD": [mri_effects.get(i, 0.0) for i in range(93)],
            "PET_Effect_SD": [pet_effects.get(i, 0.0) for i in range(93)],
        })
        roi_df.to_csv(DATA_DIR / "roi_metadata.csv", index=False)

    return df, modality_indices


def load_binary_task(
    df: pd.DataFrame,
    pos_label: str,
    neg_label: str,
    modalities: Tuple[str, ...] = ("MRI", "PET", "CSF"),
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, List[int]]]:
    """Extract X, y (1=pos_label, 0=neg_label), feature names, and relative modality slices."""
    sub = df[df["Diagnosis"].isin([pos_label, neg_label])].reset_index(drop=True)
    cols: List[str] = []
    mod_slices: Dict[str, List[int]] = {}
    cursor = 0
    if "MRI" in modalities:
        c = [f"MRI_R{i+1}" for i in range(93)]
        mod_slices["MRI"] = list(range(cursor, cursor + len(c)))
        cols.extend(c)
        cursor += len(c)
    if "PET" in modalities:
        c = [f"PET_R{i+1}" for i in range(93)]
        mod_slices["PET"] = list(range(cursor, cursor + len(c)))
        cols.extend(c)
        cursor += len(c)
    if "CSF" in modalities:
        c = list(CSF_NAMES)
        mod_slices["CSF"] = list(range(cursor, cursor + len(c)))
        cols.extend(c)
        cursor += len(c)

    X = sub[cols].to_numpy(dtype=float)
    y = (sub["Diagnosis"].to_numpy() == pos_label).astype(int)
    return X, y, cols, mod_slices


def load_real_breast_cancer() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Real clinical diagnostic benchmark (UCI Breast Cancer Wisconsin, N=569, d=30)."""
    data = load_breast_cancer()
    # Positive class = malignant (0 in sklearn -> remap to 1 so positive=disease)
    X = data.data.astype(float)
    y = (data.target == 0).astype(int)
    return X, y, list(data.feature_names)


def load_custom_adni_csv(csv_path: Path) -> Tuple[pd.DataFrame, Dict[str, List[int]]]:
    """Drop-in loader for real ADNI extracted feature CSV (columns: Diagnosis, MRI_R1..R93, PET_R1..R93, CSF_*)."""
    df = pd.read_csv(csv_path)
    required = ["Diagnosis"] + [f"MRI_R{i+1}" for i in range(93)] + [f"PET_R{i+1}" for i in range(93)] + CSF_NAMES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Custom ADNI CSV missing {len(missing)} required columns, e.g. {missing[:5]}")
    modality_indices = {
        "MRI": list(range(0, 93)),
        "PET": list(range(93, 186)),
        "CSF": list(range(186, 189)),
    }
    return df, modality_indices
