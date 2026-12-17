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
| 2026-12-16 | Work is committed straight to main and pushed once the tests pass. |
| 2026-12-16 | Step 3 rules: one split per check-up curve (techniques 3 and 5, cycles 0 to 2), each from its own curve's readings only. Fixed = E_rev = 1.18 V, constant, so the reference targets reproduce. Catalyst voltage at the 10 lowest steps (0.01 to 0.1 A/cm²) = V − i × HFR − 1.18 (measured i); least-squares line against log10(i) gives the Tafel slope; catalyst part = that line at the 3 A/cm² step; resistance part = i × HFR at 3 A/cm²; bubbles and rest = what is left. |
| 2026-12-16 | Step 3: a missing HFR at a low step is filled with the HFR of the nearest low step of the same curve (on a tie, the higher current); counted in n_hfr_filled. No split if a low hold, the 3 A/cm² hold or its HFR is missing. |
| 2026-12-16 | Temperature is not near-constant (correction by Vadi, checked): at 3 A/cm², technique 3, cycle 2, before 13,600 h, the cell block runs from 69.4 to 80.6 °C (5th to 95th percentile), and 10 curves are at 23.7 to 31.3 °C. Step 3 stores T with each split; step 4 handles the temperature effect (E_rev changes by about −0.85 mV/K) and flags the cold curves. |
| 2026-12-17 | Step 3b (fixes after the independent Codex review of 5325cac): (1) HFR = first negative-to-positive −Im(Z) crossing; a positive first point (artefact at 10 kHz, 66 sweeps) is skipped and flagged in first_point_positive. Effect before 13,600 h: catalyst part at most 0.091 mV (23 curves), matching Codex. |
| 2026-12-17 | Step 3b fix 2: every reading and split gets available_at = the time of the last raw row of its hold and EIS labels, all pieces and sweeps (the cautious choice, approved by Vadi); for a split, the latest of its curve. t stays (time of the voltage hold). Every forecast cut-off is applied to available_at, never to t. A permanent no-peeking test cuts the raw rows before processing (76.25 h mid-sweep, 1,000, 2,000, 5,000, 13,600 h) and checks every reading and split with available_at < cut is identical. With the old t rule it fails at 76.25 h; at the planned cut-offs the old rule happened not to leak. Curve counts by available_at: 19 / 39 / 96 / 261 (unchanged). |
| 2026-12-17 | Step 3b fix 3: a physical run = rows in file order with the same (tech, loop, cyc) and rising step numbers (new run where the label changes or the step goes down). An EIS from another run than its hold is not used (eis_other_run, 1 case: technique 5, loop 264). A split whose 11 readings come from more than one run gets no split ("mixed runs": technique 5, loop 264, cycles 0 and 1; cycle 1 also lacks its 3 A/cm² hold). 63 labels span more than one run (loop 45: 1, loop 97: 1, loop 264: 61); no hold piece or sweep spans two runs. Nothing before 13,600 h changes. |
| 2026-12-17 | Step 3b fix 4: a split is ok only if all 10 low steps are usable (finite V, measured i > 0, finite HFR after filling), the 3 A/cm² reading has finite V, i > 0 and finite HFR, the readings come from one run, and every result is finite. The fit uses only usable low steps. New reasons: "non-positive current", "non-finite result". No count changes on this data. (The guard showed that an older test had quietly fitted 8 points where two voltages were empty; the test is fixed.) |
| 2026-12-17 | The temperature is a sensor error in cold spells (readings of 21 to 45 °C while the HFR, 122 to 125 mΩ·cm², and the voltage match the neighbouring loops). Superseded below: step 4 flags only the three cold spells. |
| 2026-12-17 | Step 4 also flags Tafel fits with low R² (worst: 0.872, technique 5, loop 98, cycle 0). |
| 2026-12-17 | Step 4 decisions (Vadi): (1) the unreliable temperature is flagged only in the three cold spells 8,075.9 to 8,463.0, 8,786.3 to 8,786.4 and 9,548.9 to 9,759.2 h, not the whole 8,076 to 9,759 h window (that window would flag 4,241 readings that are not cold, mostly loops 163 to 183 at 79 to 80 °C). (2) Event flags: overlap, plus the first technique 3 and technique 5 curve after each event. (3) Temperature handling as planned: E_rev(T) = 1.18 − 0.00085 × (T − 80 °C) V re-split; corrections to 80 °C only for parts with a clear slope (> 2 standard errors) and only if they lower loop-to-loop scatter; slopes for forecasts estimated only from data available before each cut-off; inside the cold spells, T from the median of the nearest reliable loops. (4) Tafel fits with R² < 0.99 are flagged only, never dropped. |
| 2026-12-17 | Step 4a: clean = available_at < 13,600 h. Each documented event is matched to the longest raw-data gap (> 0.5 h) starting within 30 h of its documented time; its interval is that gap, or else documented time + duration. 14 of 19 events have a gap; pump error 5,609 h, water supply fail 5,704 h, data extraction 7,742 h, heater/pump ageing 14,102 h and bench transfer 15,128 h have none. Every gap before 13,600 h belongs to an event. CLAUDE.md also lists "power failures and maintenance" after 13,600 h without times; they are not in the event table. |
| Earlier | Scoring only up to 13,600 h. Cut-offs at 1,000, 2,000 and 5,000 h. No neural networks. Chemistry for cross-checks only. Datasets never mixed. Test rules fixed before any forecast (step 6). |

## Open

- Is the goal above right? Vadi to confirm, also with Prof. Kriechbaumer.

## Status

| Step | Status |
| --- | --- |
| 0 Set up the project | Done |
| 1 Load the raw data file | Done: 10,152,317 rows, loops 0 to 409, 0.003 to 21,689.035 h, techniques 1 to 5 |
| 2 Pick one reading per check-up step | Done (rebuilt from the handover): 71,959 readings from 2,402 curves; loop 0 1.9243 V, 122.70 mΩ·cm²; loop 1 1.9194 V, 120.26 mΩ·cm²; 28 tests pass |
| 3b Fixes after the Codex review | Done: missing HFRs 70 → 5; 2,396 splits (1,561 before 13,600 h); reference splits unchanged; catalyst part before 13,600 h changed by at most 0.091 mV; available_at and no-peeking test; 52 tests pass |
| 3 Split the voltage | Done: 2,397 of 2,402 curves split (1,561 before 13,600 h). Loop 1: 1.9194 = 1.18 + 0.3607 + 0.3609 + 0.0178 V, Tafel 49.2 mV/dec. Loop 260: 2.0002 = 1.18 + 0.3912 + 0.4138 + 0.0152 V, Tafel 59.4 mV/dec. 39 tests pass |
| 4a Clean window and events | Done: clean window 6,584,038 raw rows, 46,840 readings, 1,563 curves, 1,561 splits. Event overlaps in the clean window: loop 45 cycles 0 and 2 (2,344 h), loop 97 cycle 0 (5,057 h); 20 first-after-event curves (19 with a split). 59 tests pass |
| 4b to 4d | Next (4b findings go to Vadi before anything is flagged) |
| 5 to 15 | Not started |

## Data notes (step 2)

- Every normal check-up hold is exactly 30 rows, 1 s apart; the last 10 rows span 9 s in all 71,923 normal holds.
- The wait before an EIS adds no rows to a hold; it falls between the hold and its EIS (laptop report; not re-checked in the rebuild).
- 36 odd-length holds, all from interruptions and restarts: technique 5, loop 264 (13,772 to 13,777 h, outside the clean window): 13 with 60 rows and 17 with 90 rows, because cycle labels switch at almost every full hour; technique 3, loop 45: 10 rows (stopped at 2,344.35 h, power maintenance) and 33 rows (3 stray rows from the restart 5 h later); technique 3, loop 97: 33 rows (restart at 5,058.6 h, scheduled data extraction); 7 rows (technique 5, loop 67), 9 rows (technique 5, loop 325, 16,972 h bench transfer), 15 rows (technique 3, loop 330).
- 5 readings have no HFR (1 before 13,600 h): 3 holds have no EIS at all, 1 sweep never reaches zero, and 1 EIS comes from another run than its hold (technique 5, loop 264). None is at 3 A/cm² before 13,600 h. (Before fix 1 of step 3b it was 70: 66 sweeps start with a single positive point at 10 kHz, then go negative and cross normally; the old rule gave them no HFR.)
- One EIS has no hold: technique 3, loop 229, cycle 0, step 41 (that curve only holds steps 42 to 58).
- Rows with f = 0 inside EIS steps hold Re(Z) = 0 and −Im(Z) = −0.0; they are dropped before the HFR is read.

## Data notes (step 3)

- 6 curves have no split (2,396 of 2,402 split): technique 3, loop 45, cycle 2 (one stray reading from the 2,344 h restart); technique 3, loop 229, cycle 0 (only steps 42 to 58); 3 interrupted curves after 13,600 h (technique 3, loop 330, cycle 1; technique 5, loop 264, cycle 1; technique 5, loop 325, cycle 0), all missing the 3 A/cm² hold; and technique 5, loop 264, cycle 0 (mixed runs).
- Since step 3b only one curve needs a filled low-step HFR: technique 5, loop 264, cycle 1 (its EIS came from another run), which has no split anyway (before step 3b: 64 curves, 23 before 13,600 h). The fill rule stays as a safeguard.
- Tafel fit quality (R²): median 0.9988, 1st percentile 0.9918, lowest 0.872 (technique 5, loop 98, cycle 0, 5,133 h, shortly after the 5,057 h data extraction restart).
- Cold curves at 3 A/cm², technique 3, cycle 2: loops 158 to 162 (8,232 to 8,438 h, 23.7 to 28.2 °C) and loops 184 to 188 (9,550 to 9,759 h, 29.5 to 31.3 °C; ends just before the 9,764 h potentiostat failure). Sensor error (see Decisions, 2026-12-17).

## Next step

Line-by-line explanation: part 4 (step 2 main() and tests), the step 3 code and the step 3b changes. Then propose step 4 (plan first, wait for Vadi's OK): mark the clean window (by available_at), flag the documented events, flag the unreliable temperature window (8,075.9 to 9,759.2 h), handle the temperature effect, flag low-R² Tafel fits, add the wait_s column.
