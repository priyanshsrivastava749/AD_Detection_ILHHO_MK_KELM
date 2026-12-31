"""Configuration, metadata, and exact paper reference values (Sheng et al., 2024)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
OPT_DIR = RESULTS_DIR / "optimization"
CLS_DIR = RESULTS_DIR / "classification"
FIG_DIR = RESULTS_DIR / "figures"

for _d in (DATA_DIR, OPT_DIR, CLS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PROJECT_META = {
    "title": "Hybrid Multimodal Machine Learning for Detecting Alzheimer's Disease",
    "subtitle": "Replication & Enhanced ILHHO-MK-KELM++ Framework (MRI + PET + CSF)",
    "reference_paper": (
        "J. Sheng, Q. Zhang, Q. Zhang, L. Wang, Z. Yang, Y. Xin, B. Wang, "
        "\"A hybrid multimodal machine learning model for Detecting Alzheimer's disease,\" "
        "Computers in Biology and Medicine, vol. 170, p. 108035, 2024. "
        "doi:10.1016/j.compbiomed.2024.108035"
    ),
    "guide_name": "Dr. Om Prakash Singh",
    "guide_designation": "Assistant Professor, Department of Computer Science & Engineering",
    "institute": "Indian Institute of Information Technology (IIIT) Bhagalpur",
    "department": "Department of Computer Science & Engineering",
    "report_date": "29 December 2026",
    "team_members": [
        ("Priyansh Kumar",  "23105108036"),
        ("Shaili Sugandha", "23105108053"),
        ("Ruchi Kumari",    "23105108047"),
        ("Neha Kumari",     "24105108906"),
        ("Rajneesh Raj",    "23105108033"),
    ],
}

RANDOM_SEED = 42

# Paper KELM settings (Section 2.1)
PAPER_KELM_C = 88.0
PAPER_KELM_GAMMA_LITERAL = 1024.0  # Literal Eq. 5 parameter reported in paper (causes underflow!)
PAPER_KELM_SIGMA_BW = 1024.0       # Common KELM MATLAB bandwidth interpretation: exp(-||x-y||^2 / sigma)

# Paper wrapper fitness weight (Eq. 31)
FITNESS_W = 0.95

# All 93 ROIs from Sheng et al. (2024), Table 18 (Kabani et al., 1998 atlas)
ROI_NAMES = [
    "medial front-orbital gyrus right",            # R1
    "middle frontal gyrus right",                  # R2
    "lateral ventricle left",                      # R3
    "insula right",                                # R4
    "precentral gyrus right",                      # R5
    "lateral front-orbital gyrus right",           # R6
    "cingulate region right",                      # R7
    "lateral ventricle right",                     # R8
    "medial frontal gyrus left",                   # R9
    "superior frontal gyrus right",                # R10
    "globus pallidus right",                       # R11 (paper spelling: palladus)
    "globus pallidus left",                        # R12 (paper spelling: palladus)
    "putamen left",                                # R13
    "inferior frontal gyrus left",                 # R14
    "putamen right",                               # R15
    "frontal lobe WM right",                       # R16
    "parahippocampal gyrus left",                  # R17
    "angular gyrus right",                         # R18
    "temporal pole right",                         # R19
    "subthalamic nucleus right",                   # R20
    "nucleus accumbens right",                     # R21
    "uncus right",                                 # R22
    "cingulate region left",                       # R23
    "fornix left",                                 # R24
    "frontal lobe WM left",                        # R25
    "precuneus right",                             # R26
    "subthalamic nucleus left",                    # R27
    "posterior limb of internal capsule inc. cerebral peduncle left",   # R28
    "posterior limb of internal capsule inc. cerebral peduncle right",  # R29
    "hippocampal formation right",                 # R30
    "inferior occipital gyrus left",               # R31
    "superior occipital gyrus right",              # R32
    "caudate nucleus left",                        # R33
    "supramarginal gyrus left",                    # R34
    "anterior limb of internal capsule left",      # R35
    "occipital lobe WM right",                     # R36
    "middle frontal gyrus left",                   # R37
    "superior parietal lobule left",               # R38
    "caudate nucleus right",                       # R39
    "cuneus left",                                 # R40
    "precuneus left",                              # R41
    "parietal lobe WM left",                       # R42
    "temporal lobe WM right",                      # R43
    "supramarginal gyrus right",                   # R44
    "superior temporal gyrus left",                # R45
    "uncus left",                                  # R46
    "middle occipital gyrus right",                # R47
    "middle temporal gyrus left",                  # R48
    "lingual gyrus left",                          # R49
    "superior frontal gyrus left",                 # R50
    "nucleus accumbens left",                      # R51
    "occipital lobe WM left",                      # R52
    "postcentral gyrus left",                      # R53
    "inferior frontal gyrus right",                # R54
    "precentral gyrus left",                       # R55
    "temporal lobe WM left",                       # R56
    "medial front-orbital gyrus left",             # R57
    "perirhinal cortex right",                     # R58
    "superior parietal lobule right",              # R59
    "lateral front-orbital gyrus left",            # R60
    "perirhinal cortex left",                      # R61
    "inferior temporal gyrus left",                # R62
    "temporal pole left",                          # R63
    "entorhinal cortex left",                      # R64
    "inferior occipital gyrus right",              # R65
    "superior occipital gyrus left",               # R66
    "lateral occipitotemporal gyrus right",        # R67
    "entorhinal cortex right",                     # R68
    "hippocampal formation left",                  # R69
    "thalamus left",                               # R70
    "parietal lobe WM right",                      # R71
    "insula left",                                 # R72
    "postcentral gyrus right",                     # R73
    "lingual gyrus right",                         # R74
    "medial frontal gyrus right",                  # R75
    "amygdala left",                               # R76
    "medial occipitotemporal gyrus left",          # R77
    "parahippocampal gyrus right",                 # R78
    "anterior limb of internal capsule right",     # R79
    "middle temporal gyrus right",                 # R80
    "occipital pole right",                        # R81
    "corpus callosum",                             # R82
    "amygdala right",                              # R83
    "inferior temporal gyrus right",               # R84
    "superior temporal gyrus right",               # R85
    "middle occipital gyrus left",                 # R86
    "angular gyrus left",                          # R87
    "medial occipitotemporal gyrus right",         # R88
    "cuneus right",                                # R89
    "lateral occipitotemporal gyrus left",         # R90
    "thalamus right",                              # R91
    "occipital pole left",                         # R92
    "fornix right",                                # R93
]

CSF_NAMES = ["CSF_Abeta42", "CSF_t_tau", "CSF_p_tau"]

# Paper Table 17: Subject demographics (ADNI, N=202)
PAPER_DEMOGRAPHICS = {
    "AD":  {"n": 51, "age": (75.2, 7.4), "mmse": (23.8, 2.0), "edu": (14.7, 3.6), "cdr": (0.7, 0.3)},
    "MCI": {"n": 99, "age": (75.3, 7.0), "mmse": (27.1, 1.7), "edu": (15.9, 2.9), "cdr": (0.5, 0.0)},
    "NC":  {"n": 52, "age": (75.3, 5.2), "mmse": (29.0, 1.2), "edu": (15.8, 3.2), "cdr": (0.0, 0.0)},
}

# Paper Tables 19-22: Reported ILHHO-KELM metrics on ADNI (mean, sd)
PAPER_MODALITY_RESULTS = {
    "Accuracy": {
        "AD vs. NC":  {"MRI": (0.981, 0.040), "PET": (0.972, 0.045), "CSF": (0.852, 0.119),
                       "MRI+PET": (0.990, 0.032), "MRI+CSF": (0.982, 0.057), "PET+CSF": (0.981, 0.040),
                       "MRI+PET+CSF": (0.992, 0.026)},
        "MCI vs. AD": {"MRI": (0.88077, 0.059), "PET": (0.819, 0.074), "CSF": (0.673, 0.021),
                       "MRI+PET": (0.900, 0.056), "MRI+CSF": (0.88083, 0.061), "PET+CSF": (0.847, 0.077),
                       "MRI+PET+CSF": (0.920, 0.042)},
        "MCI vs. NC": {"MRI": (0.901, 0.110), "PET": (0.894, 0.047), "CSF": (0.723, 0.074),
                       "MRI+PET": (0.921, 0.078), "MRI+CSF": (0.919, 0.070), "PET+CSF": (0.914, 0.064),
                       "MRI+PET+CSF": (0.946, 0.044)},
    },
    "Specificity": {
        "AD vs. NC":  {"MRI": (0.983, 0.053), "PET": (0.963, 0.078), "CSF": (0.887, 0.098),
                       "MRI+PET": (1.000, 0.000), "MRI+CSF": (1.000, 0.000), "PET+CSF": (0.980, 0.063),
                       "MRI+PET+CSF": (1.000, 0.000)},
        "MCI vs. AD": {"MRI": (0.670, 0.177), "PET": (0.503, 0.200), "CSF": (0.037, 0.078),
                       "MRI+PET": (0.767, 0.178), "MRI+CSF": (0.707, 0.192), "PET+CSF": (0.587, 0.201),
                       "MRI+PET+CSF": (0.803, 0.134)},
        "MCI vs. NC": {"MRI": (0.807, 0.182), "PET": (0.717, 0.200), "CSF": (0.440, 0.178),
                       "MRI+PET": (0.827, 0.113), "MRI+CSF": (0.870, 0.153), "PET+CSF": (0.753, 0.173),
                       "MRI+PET+CSF": (0.887, 0.136)},
    },
    "Precision": {
        "AD vs. NC":  {"MRI": (0.983, 0.053), "PET": (0.967, 0.070), "CSF": (0.870, 0.120),
                       "MRI+PET": (0.986, 0.045), "MRI+CSF": (0.986, 0.045), "PET+CSF": (0.983, 0.053),
                       "MRI+PET+CSF": (1.000, 0.000)},
        "MCI vs. AD": {"MRI": (0.858, 0.070), "PET": (0.799, 0.066), "CSF": (0.669, 0.018),
                       "MRI+PET": (0.895, 0.071), "MRI+CSF": (0.873, 0.078), "PET+CSF": (0.828, 0.076),
                       "MRI+PET+CSF": (0.911, 0.056)},
        "MCI vs. NC": {"MRI": (0.917, 0.093), "PET": (0.877, 0.051), "CSF": (0.743, 0.057),
                       "MRI+PET": (0.919, 0.100), "MRI+CSF": (0.926, 0.072), "PET+CSF": (0.903, 0.068),
                       "MRI+PET+CSF": (0.955, 0.064)},
    },
    "MCC": {
        "AD vs. NC":  {"MRI": (0.965, 0.074), "PET": (0.948, 0.084), "CSF": (0.715, 0.236),
                       "MRI+PET": (0.982, 0.058), "MRI+CSF": (0.969, 0.098), "PET+CSF": (0.965, 0.074),
                       "MRI+PET+CSF": (0.985, 0.049)},
        "MCI vs. AD": {"MRI": (0.740, 0.128), "PET": (0.589, 0.178), "CSF": (0.071, 0.149),
                       "MRI+PET": (0.783, 0.125), "MRI+CSF": (0.737, 0.141), "PET+CSF": (0.656, 0.184),
                       "MRI+PET+CSF": (0.826, 0.095)},
        "MCI vs. NC": {"MRI": (0.759, 0.311), "PET": (0.768, 0.105), "CSF": (0.287, 0.258),
                       "MRI+PET": (0.834, 0.162), "MRI+CSF": (0.827, 0.155), "PET+CSF": (0.812, 0.140),
                       "MRI+PET+CSF": (0.887, 0.092)},
    },
}

# Paper Table 23: SOTA Accuracy Comparison (transcribed verbatim)
PAPER_SOTA_TABLE23 = [
    ("Gupta et al. [111]",  2013, 0.9470, 0.8810, 0.8630),
    ("Li et al. [112]",     2015, 0.9140, 0.7010, 0.7740),
    ("Payan et al. [113]",  2015, 0.9539, 0.8684, 0.9211),
    ("Zu et al. [114]",     2016, 0.9595, None,   0.8026),
    ("Zhang et al. [115]",  2023, 0.9764, None,   None),
    ("Ortiz et al. [116]",  2016, 0.9000, 0.8400, 0.8300),
    ("Billones et al. [117]", 2016, 0.9833, 0.9389, 0.9167),
    ("Shi et al. [118]",    2017, 0.9713, None,   0.8724),
    ("Choi and Jin [119]",  2018, 0.9600, None,   0.8420),
    ("Tufail et al. [120]", 2022, 0.8921, 0.7170, 0.6225),
    ("Zhao et al. [121]",   2022, 0.9992, 0.8843, 0.9076),
    ("Kanwal et al. [122]", 2023, 0.9202, 0.9109, 0.9133),
    ("Sheng et al. (Paper)", 2024, 0.9920, 0.9200, 0.9460),
]

# Top paper-reported brain ROIs (Section 6.3, Fig. 18)
PAPER_TOP_MRI_ROIS = [("R69", "hippocampal formation left", 25),
                      ("R30", "hippocampal formation right", 24),
                      ("R80", "middle temporal gyrus right", 22)]
PAPER_TOP_PET_ROIS = [("R44", "supramarginal gyrus right", 22),
                      ("R41", "precuneus left", 21),
                      ("R68", "entorhinal cortex right", 21),
                      ("R88", "medial occipitotemporal gyrus right", 20)]
