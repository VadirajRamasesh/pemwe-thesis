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
# Catalyst part from a Tafel line fitted on the mean of the three cycles of each check-up (added after step 4d).
SPLIT_3C_PARQUET = PROCESSED_DIR / "split_3c.parquet"

# Documented events (dataset documentation, Table 3, as listed in CLAUDE.md): time (h), duration (h) if given, what.
EVENTS = [
    (2_344, None, "power maintenance"),
    (5_057, None, "scheduled data extraction"),
    (5_609, None, "pump error"),
    (5_704, None, "water supply fail"),
    (7_009, 20, "PC failure"),
    (7_742, None, "scheduled data extraction"),
    (9_764, None, "potentiostat failure"),
    (11_891, None, "PC failure"),
    (12_115, None, "scheduled data extraction"),
    (13_145, 35, "PC failure"),
    (13_608, 117, "analytical measurements on another bench"),
    (13_845, None, "bench transfer"),
    (14_102, 1_006, "heater failures and assumed pump ageing"),
    (15_128, None, "bench transfer"),
    (16_654, None, "analytical measurements on another bench"),
    (16_972, None, "bench transfer"),
    (19_048, None, "analytical measurements on another bench"),
    (19_511, None, "analytical measurements on another bench"),
    (19_856, None, "analytical measurements on another bench"),
]

# Step 4b: the temperature sensor is wrong in these spells (h, edges included): it reads 21 to 49 °C while the HFR
# and voltage match the neighbouring loops. Spell 1 starts at the raw sensor drop (81.6 -> 66.8 °C in 6 s at
# 8,039.2065 h). Spells 1 and 3 end where the raw temperature is back above 50 °C (last row below: 8,474.82 and
# 9,761.38 h), rounded outward to 0.1 h, so the stress and start-stop rows are covered for step 12. The other edges
# are the first and last cold check-up reading, rounded outward to 0.1 h.
COLD_SPELLS_H = [(8_039.206, 8_474.9), (8_786.2, 8_786.4), (9_548.8, 9_761.4)]

# Step 4b: documented events that leave no data gap but show in the raw data: interval (h) from the raw rows,
# rounded outward to 0.1 h. Pump error (5,609 h; Table 3 marks the heater "unstable"): the temperature falls from
# 80 to 31 °C and the current at 2 V from 3.4 to 1.8 A/cm² (last row at 79 °C or more before the dip: 5,609.37 h;
# first after: 5,610.54 h). A real dip, not a sensor error.
EVENT_RAW_INTERVALS_H = {5_609: (5_609.3, 5_610.6)}

# Step 4d: a Tafel fit with R² below this is flagged (low_r2), never dropped.
LOW_R2 = 0.99

# Output of step 4: one row per check-up curve (the split plus flags), and the event table.
CURVES_PARQUET = PROCESSED_DIR / "curves.parquet"
EVENTS_PARQUET = PROCESSED_DIR / "events.parquet"

# Forecast cut-offs (h). Anything a forecast uses must have available_at before its cut-off.
CUTOFFS_H = [1_000, 2_000, 5_000]

# Step 4c: E_rev(T) = E_REV_V + E_REV_DVDT_V_PER_K x (T - E_REV_T_REF_C), with T in °C (about -0.85 mV/K for
# liquid water near 80 °C); exactly 1.18 V at 80 °C. Parts are corrected to this reference temperature.
E_REV_T_REF_C = 80.0
E_REV_DVDT_V_PER_K = -0.00085
# Step 4c: inside a cold spell a reading's temperature is replaced by the median of the same check-up step in the
# last T_SUB_LOOPS reliable loops before the spell started (earlier data only).
T_SUB_LOOPS = 5

# Output of step 4c: the curves with the E_rev(T) split, the temperature slopes per cut-off, and the parts
# corrected to 80 °C per cut-off.
CURVES_T_PARQUET = PROCESSED_DIR / "curves_t.parquet"
SLOPES_PARQUET = PROCESSED_DIR / "t_slopes.parquet"
CURVES_80_PARQUET = PROCESSED_DIR / "curves_80.parquet"

# Output of step 5: the recovery after start-stop per cut-off and cycle, and the forecast input (every part at
# 80 °C and on the recovered level, per cut-off).
RECOVERY_PARQUET = PROCESSED_DIR / "recovery.parquet"
FLAGS_AT_PARQUET = PROCESSED_DIR / "flags_at.parquet"  # step 5b: event flags as known at each cut-off
FORECAST_INPUT_PARQUET = PROCESSED_DIR / "forecast_input.parquet"

# Output of step 7a: the truth for scoring (TEST_RULES.md, R6): one row per technique 5 check-up in the clean
# window, the mean of its three curves.
TRUTH_PARQUET = PROCESSED_DIR / "truth.parquet"

# Output of step 7c: the fits of the four models (TEST_RULES.md, R4) and their forecasts with the 90 % band at every
# truth check-up after each cut-off.
FORECAST_FITS_PARQUET = PROCESSED_DIR / "forecast_fits.parquet"
FORECASTS_PARQUET = PROCESSED_DIR / "forecasts.parquet"

# Output of step 7d: the scores of the forecasts (TEST_RULES.md, R6), over the whole window and per 1,000 h after
# the cut-off.
SCORES_PARQUET = PROCESSED_DIR / "scores.parquet"
SCORES_BY_HORIZON_PARQUET = PROCESSED_DIR / "scores_by_horizon.parquet"
# The split forecast's bias, RMSE and per-1,000 h errors: diagnostics, not scores (R6 scores it by MAE and end miss
# only; Codex review of steps 5b to 8, fix 5).
SPLIT_DIAGNOSTICS_PARQUET = PROCESSED_DIR / "split_diagnostics.parquet"

# Output of step 8c: the main comparison (TEST_RULES.md, R6: the split forecast against each of the four models
# fitted to V) and which part carries the miss of V.
COMPARISON_PARQUET = PROCESSED_DIR / "comparison.parquet"
MISS_BY_PART_PARQUET = PROCESSED_DIR / "miss_by_part.parquet"

# Plots after step 8 (python -m pemwe.plots): PDF and PNG files, kept in git.
FIGURES_DIR = ROOT / "figures"
