"""Fixed settings used by every step: folder paths and facts from the test protocol."""
from pathlib import Path

# Project folders, found from this file's own location (src/pemwe/config.py -> project root).
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Active cell area in cm² (from the dataset documentation).
CELL_AREA_CM2 = 4.0

# The 30 set current densities of one polarization curve, in A/cm², lowest first.
# Check-up step number s holds I_SET[s // 2].
I_SET = [
    0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
    0.1, 0.15, 0.2,
    0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0,
    1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0,
]

# Forecasts are only scored against data up to this time (h); later data is disturbed by bench changes.
T_CLEAN_MAX_H = 13_600

# Output of step 1: the whole raw file as a typed table (Parquet format, fast to reload).
EC_PARQUET = PROCESSED_DIR / "ec.parquet"

# Step 2: a normal check-up hold is 30 rows, 1 s apart (30 s). Its reading is the mean of the last 10 rows (10 s).
HOLD_ROWS = 30
HOLD_TAIL_ROWS = 10

# Output of step 2: one reading per check-up step (voltage, current, temperature, HFR).
CHECKUP_PARQUET = PROCESSED_DIR / "checkup.parquet"

# Step 3: the fixed (reversible) voltage in V, kept constant. Its temperature effect is handled in step 4.
E_REV_V = 1.18
# Step 3: the Tafel line is fitted to the check-up steps with set current up to this value (A/cm²): the 10 lowest.
TAFEL_I_SET_MAX = 0.1

# Output of step 3: one voltage split per check-up curve.
SPLIT_PARQUET = PROCESSED_DIR / "split.parquet"
