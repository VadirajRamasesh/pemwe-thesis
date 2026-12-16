# Decisions log

## Goal

Code that splits the cell voltage into resistance and catalyst parts, removes the small part that recovers after start-stop, forecasts each part from early data (1,000, 2,000 and 5,000 h), measures what a short test misses, and warns early which part is likely ageing.

## Decisions

| Date | Decision |
| --- | --- |
| 2026-12-15 | The code lives in its own folder on Vadi's laptop and is worked on with Claude Code. Step 0 was set up in a Claude chat and handed over as a zip. |
| 2026-12-15 | After each step, the new code is explained line by line. |
| 2026-12-15 | Start-stop is not a thesis topic of its own. The recovery (about 3 mV at 3 A/cm²) is measured in step 5 and removed before forecasting; the Hannover group's own work on it is cited. |
| 2026-12-15 | The alarm names the part most likely ageing and suggests a follow-up check. A look-ahead warning comes from each cell's own forecast. A second dataset is run separately. |
| 2026-12-15 | For now the code is built in the Claude chat's workspace (Vadi is at work); it moves to the laptop folder later as a zip. |
| 2026-12-15 | Step 1: measured values stored as float32 (about 7 significant digits, finer than 1 mV or 0.01 mOhm), time as float64. The −Im(Z) column is called `neg_ImZ`. The loader stops if the file's header is not exactly as documented. |
| 2026-12-16 | The project moves to a private GitHub repository (VadirajRamasesh/pemwe-thesis) so Claude Code on the web can work on it. The raw data file is stored in git as five pieces under data/raw_parts/ and rebuilt with `python -m pemwe.get_data`. |
| 2026-12-16 | Step 2 was built on the laptop but could not be brought over; it is rebuilt here from the laptop report in notes/handover_2026-12-16.md. |
| 2026-12-16 | requirements-lock.txt (pip freeze --exclude-editable) pins the exact versions. Made in the cloud container: Python 3.13, pandas 3.1.2, numpy 2.5.5, pyarrow 26.0.1. |
| 2026-12-16 | Step 2 rules: hold reading = mean of the last 10 rows (10 s) for time, current and voltage, median for temperature. HFR = first −Im(Z) zero crossing (high to low frequency), linearly interpolated, × 4 cm², in mΩ·cm². Where one label (tech, loop, cyc, step) holds more than one run or sweep, the longest piece is used and the rest are counted in flag columns. |
| 2026-12-16 | The loop 97 interruption at 5,058.6 h is documented (scheduled data extraction, 5,057 h). |
| 2026-12-16 | Step 4 adds a wait_s column (wait before each EIS). |
| 2026-12-16 | Step 3 reference split as in notes/handover_2026-12-16.md (Vadi's answer 4). The step 3 plan must propose a rule for curves with a missing HFR at the low steps. |
| Earlier | Scoring only up to 13,600 h. Cut-offs at 1,000, 2,000 and 5,000 h. No neural networks. Chemistry for cross-checks only. Datasets never mixed. Test rules fixed before any forecast (step 6). |

## Open

- Is the goal above right? Vadi to confirm, also with Prof. Kriechbaumer.

## Status

| Step | Status |
| --- | --- |
| 0 Set up the project | Done |
| 1 Load the raw data file | Done: 10,152,317 rows, loops 0 to 409, 0.003 to 21,689.035 h, techniques 1 to 5 |
| 2 Pick one reading per check-up step | Done (rebuilt from the handover): 71,959 readings from 2,402 curves; loop 0 1.9243 V, 122.70 mΩ·cm²; loop 1 1.9194 V, 120.26 mΩ·cm²; 28 tests pass |
| 3 to 15 | Not started |

## Data notes (step 2)

- Every normal check-up hold is exactly 30 rows, 1 s apart; the last 10 rows span 9 s in all 71,923 normal holds.
- The wait before an EIS adds no rows to a hold; it falls between the hold and its EIS (laptop report; not re-checked in the rebuild).
- 36 odd-length holds, all from interruptions and restarts: technique 5, loop 264 (13,772 to 13,777 h, outside the clean window): 13 with 60 rows and 17 with 90 rows, because cycle labels switch at almost every full hour; technique 3, loop 45: 10 rows (stopped at 2,344.35 h, power maintenance) and 33 rows (3 stray rows from the restart 5 h later); technique 3, loop 97: 33 rows (restart at 5,058.6 h, scheduled data extraction); 7 rows (technique 5, loop 67), 9 rows (technique 5, loop 325, 16,972 h bench transfer), 15 rows (technique 3, loop 330).
- 70 readings have no HFR (24 before 13,600 h): 67 have an EIS with no crossing (66 already ≥ 0 at the first, highest frequency; 1 never ≥ 0), 3 have no EIS at all. 53 are at 0.01 A/cm², the rest at 0.02 to 0.4 A/cm². None is at 3 A/cm² before 13,600 h.
- One EIS has no hold: technique 3, loop 229, cycle 0, step 41 (that curve only holds steps 42 to 58).
- Rows with f = 0 inside EIS steps hold Re(Z) = 0 and −Im(Z) = −0.0; they are dropped before the HFR is read.

## Next step

Propose step 3, the voltage split (plan first, wait for Vadi's OK). Test: reproduce the 75 h and 13,462 h splits.
