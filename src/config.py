"""Single place for paths, constants and analysis parameters.

Definitions are described in docs/analysis_plan.md.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- frozen data snapshot -------------------------------------------------
DATA_FILE = ROOT / "data" / "raw" / "Datos definitivos 2018-2021.xlsx"
DATA_SHA256 = "445668b21f08900476eaa21e4d38bd02d74fc3658be0cb8e6507322f7e110e1d"
SHEET_COURSE = "Analisis"          # Data Analysis course, one row per enrolment
SHEET_DOWNSTREAM = "Control"       # Integrated Quality Control and Management course
SHEET_SOCIO = "Variables sociodemograficas"

# ---- output locations -----------------------------------------------------
DERIVED = ROOT / "data" / "derived"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
NUMBERS = OUTPUTS / "numbers"
RESULTS_JSON = OUTPUTS / "results.json"
MANIFEST = OUTPUTS / "MANIFEST.sha256"
MANUSCRIPT_DIR = ROOT / "manuscript"
MANUSCRIPT_TEX = "manuscript_EJEE.tex"

# ---- course structure (from the data; verified by tests) ------------------
WEIGHTS = (25, 25, 30, 20)          # P1, P2, P3, FINAL in percent
SCORE_COLUMNS = ("P1", "P2", "P3", "FINAL")
PASS_MARK = 3.0                      # official pass mark on the 0-5 scale

# ---- definitions (docs/analysis_plan.md) ----------------------------------
PASS_THRESHOLD = 2.95                # grades are reported to one decimal; 2.95 rounds to 3.0
OFFICIAL_OUTCOME = {"APROBADA": "Pass", "PERDIDA": "Fail", "RETIRADA": "Withdrawn"}
REMOTE_FROM_PERIOD = 202010          # first pandemic-affected semester

# ---- reproducibility ------------------------------------------------------
SEED = 2026
N_BOOT = 2000                        # cluster bootstrap replicates (students resampled)
N_BOOT_PERIOD = 1000                 # replicates for period-specific intervals

# parallel workers for cross-validation folds (results do not depend on this value)
import os as _os
N_JOBS = int(_os.environ.get("REPRO_JOBS", "-1"))
