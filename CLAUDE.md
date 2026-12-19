# PEMWE thesis: instructions for Claude Code

Read this file, DECISIONS.md and TEST_RULES.md (the approved step 6 test rules) at the start of every session.

## Who and what

- Vadi (Vadiraj Ramasesh), M.Sc. Hydrogen Technology, TH Rosenheim (Campus Burghausen). Supervisor: Prof. Dr. D. Kriechbaumer.
- Thesis question: What does a short test miss, and does anything in the early data hint at the trouble that comes later?
- Goal: code that splits the cell voltage into resistance and catalyst parts, removes the small part that recovers after start-stop, forecasts each part from early data (1,000, 2,000 and 5,000 h), measures what a short test misses, and warns early which part is likely ageing.
- The full plan, with a status per step, is in Vadi's "PEMWE Thesis Notebook" (Project plan tab). The step list below is a copy.

## How to work with Vadi (his rules, follow them exactly)

1. Before any code: restate the goal and a short step plan, then wait for his OK.
2. Build in small steps that each run on their own. Actually run and test each one. Show the real command and its real output.
3. Keep DECISIONS.md up to date (goal, decisions, status, next step). Commit to git after each working step.
4. Rate your confidence (high / medium / low) on every non-trivial point.
5. Change only what the current step needs. No silent refactors: list suggestions and ask.
6. Never change the goal or requirements on your own. If you disagree, say so once, with the reason and an alternative, then follow his decision.
7. Stop only if a test fails and you can't fix it, a decision is his to make, or an action can't be undone. After two failed fix attempts, stop and report.
8. Never invent functions, libraries, file paths or results.
9. Never hand over a partial or stubbed version as if it were complete. Mark every placeholder with TODO and tell him.
10. End every step with: what was done, test result, confidence, next step.
11. After each step, explain the new code line by line, from scratch: what each symbol, import, function call and indentation means. Plain, simple English, short, in order, no new terms without explaining them.

## The data

- Source: open dataset from Leibniz University Hannover (Institute of Electric Power Systems, IfES), on Zenodo. One PEM water electrolysis cell run for about 21,700 h.
- Cell: 4 cm², Nafion N115, Ir-black anode (2 mg/cm²), Pt cathode (1 mg/cm²), Ti-fibre PTL with 60 nm Pt coating, water at 80 °C, ambient pressure, BioLogic BCS-815 power supply.
- The electrochemical data file (CSV, gzip-compressed, about 10.15 million rows, 207 MB) is in git as five pieces in `data/raw_parts/`. After cloning, `python -m pemwe.get_data` rebuilds it in `data/raw/` (not in git).
- Not in git yet: the analytical dataset (zip; unzip into `data/raw/analytical/` when step 14 needs it) and the two documentation PDFs (optional, `docs/`).
- Columns, in file order, and their short names in the code (see `src/pemwe/load.py`): `time/h` → `t` (h); `i/(A/cm2)` → `i` (current density, A/cm²); `voltage/V` → `V` (V); `freq/Hz` → `f` (Hz, 0 when no EIS); `Re(Z)/Ohm` → `ReZ` (Ω, whole 4 cm² cell; × 4 cm² gives Ω·cm²); `-Im(Z)/Ohm` → `neg_ImZ` (minus the imaginary part, Ω); `temperature/C` → `T` (°C); `Technique no.` → `tech`; `Technique Loops` → `loop`; `Cycle no. within technique` → `cyc`; `Step no. within cycle` → `step`. Units confirmed against the documentation (Table 2) in step 1.
- The temperature column is the cell block temperature, not the exact reaction temperature (Pt100 sensor in the anode cell block; the documentation says it contains occasional errors and irregularities).
- The temperature is a sensor error in three cold spells (`config.COLD_SPELLS_H`): 8,039.206 to 8,474.9 h (starts at the raw sensor drop, 81.6 → 66.8 °C in 6 s), 8,786.2 to 8,786.4 h and 9,548.8 to 9,761.4 h (spells 1 and 3 end where the raw temperature is back above 50 °C). Check-up readings there are about 21 to 49 °C while the voltage and HFR match the neighbouring loops. Step 4 flags these spells by time (`T_unreliable` on curves); loops 163 to 183 between them read a normal 79 to 80 °C.
- Real temperature dips (keep T as measured): loops 141 to 142, about 7,353 to 7,408 h (about 11 K low; HFR and voltage rise as predicted), a short disturbance in technique 5, loop 98, 5,131.5 h (0.09 and 0.1 A/cm² steps), and the documented pump error (5,609.3 to 5,610.6 h, down to 31 °C, during stress; it is that event's interval in step 4).
- Within a curve, the low-current steps read about 6 K cooler than the 3 A/cm² step (median 5.8 K; the cell heats itself at high current). Most of that cooling happens over the first three steps (0.01 to 0.03 A/cm²).
- The block temperature is a weak stand-in for the cell's own temperature (step 4c: the HFR slope is 6 to 10 times smaller than membrane physics predicts). The constant-1.18 V split is the main one; the E_rev-per-reading split (`*_T` columns) is reported as an upper bound of the temperature effect.
- Zero means "not recorded" in many cells (for example EIS columns during constant-current holds).

### Test routine

- Technique 1: conditioning, once.
- Then a loop of about 50 h, repeated (loops 0 to 409):
  - Technique 2, stress: 20 × [60 min at 2 V, then EIS].
  - Technique 3, check-up after stress: 3 polarization curves (cycles 0, 1, 2). Each curve = 30 current steps from 0.01 to 3 A/cm², each held 30 s, with a galvanostatic EIS after each step.
  - Technique 4, start-stop: 20 × [30 min open circuit, 30 min at 2 V, EIS].
  - Technique 5, check-up after start-stop: same as technique 3.
- In check-ups, even step numbers are the constant-current holds (`f == 0`); odd step numbers are the EIS. Set current = `I_SET[step // 2]` (see `src/pemwe/config.py`).
- EIS runs from about 10 kHz to about 100 Hz, except at the 3 A/cm² step of techniques 3 and 5 (down to about 1 Hz).
- There are often waiting times before EIS steps, during which the last point is held; this can shift check-up voltages, mainly at low current.

### Time windows and events

- Clean window for scoring: 0 to 13,600 h.
- After that: analytical measurements on other benches (13,608 h for 117 h; 16,654 h; 19,048 h; 19,511 h; 19,856 h), bench transfers (13,845 h; 15,128 h; 16,972 h), heater failures and assumed pump ageing from 14,102 h (1,006 h), power failures and maintenance.
- Inside the clean window there are smaller documented events (documentation Table 3): power maintenance 2,344 h; scheduled data extractions 5,057 h, 7,742 h, 12,115 h; pump error 5,609 h; water supply fail 5,704 h; PC failures 7,009 h (20 h), 11,891 h, 13,145 h (35 h); potentiostat failure 9,764 h. Step 4 flags them all.
- Chemistry (analytical) data exist only at the start and from about 13,600 h on. Use for cross-checks only, never as model input.

## Numbers already checked by hand (use them as test targets)

- 3 A/cm², technique 3, cycle 2: loop 0 (about 26 h) 1.9243 V, HFR 122.7 mΩ·cm²; loop 1 (about 76 h) 1.9194 V, HFR 120.3 mΩ·cm².
- Voltage reading = mean of the last 10 s of each 30 s hold. HFR = first point where −Im(Z) crosses zero going from high to low frequency, linearly interpolated, × 4 cm².
- Voltage split at about 75 h, 3 A/cm²: 1.919 = 1.180 (fixed) + 0.361 (resistance) + 0.361 (catalyst) + 0.018 V (bubbles and rest). At 13,462 h: 2.000 = 1.180 + 0.391 + 0.414 + 0.015 V.
- HFR fell from 122.7 to about 115 mΩ·cm² by about 1,500 h and crept up only slightly, to about 116.7, by 5,057 h. At the 5,057 h data extraction (gap 5,057.9 to 5,058.6 h) it stepped up by about 2 mΩ·cm², together with a jump of about +3 K in the block temperature, then kept rising to about 130.6 by 13,751 h.
- Recovery check (15 Dec 2026): technique 5 minus technique 3, same loop and cycle, 3 A/cm², t < 13,600 h: median −2.9 mV, lower in 247 of 258 loops; resistance part about −0.8 mV; median temperature difference 0.04 K.
- Noise: standard deviation about 1.8 mV.
- Curves available (technique 3, cycle 2) before 1,000 / 2,000 / 5,000 / 13,600 h: 19 / 39 / 96 / 261.

## Steps (status lives in DECISIONS.md)

| # | Step | Test that proves it works |
| --- | --- | --- |
| 0 | Set up the project: folders, decisions log, git | A first test runs |
| 1 | Load the raw data file | 10,152,317 rows; loops 0 to 409; 0 to 21,689 h |
| 2 | Pick one reading per check-up step: voltage, resistance, temperature | Early values match the numbers above |
| 3 | Split the voltage: fixed, resistance, catalyst, bubbles | 75 h and 13,462 h splits match |
| 4 | Mark the clean window (0 to 13,600 h), flag the documented events, check the effect of temperature | Row counts per window match |
| 5 | Recovery: measure what comes back after start-stop, remove it before forecasting | Reproduces the recovery check above |
| 6 | STOP POINT: write the test rules (cut-offs, models, scoring, alarm rule); Vadi approves before any forecast | Vadi approves them |
| 7 | Baseline forecast: a trend line on the total voltage | No-peeking test passes; errors scored |
| 8 | Forecast each part from 1,000, 2,000 and 5,000 h, with an error band | No-peeking test passes; errors scored |
| 9 | Alarm: catch when a part's trend changes, name the part most likely ageing, update the forecast | Detection delay and false alarms, for resistance and for total voltage |
| 10 | When the alarm fires, suggest a follow-up check (platinum → coating, iridium → catalyst, fluoride or hydrogen leakage → membrane) | Rule from published physics, labelled as not proven by this data |
| 11 | Look-ahead warning from the cell's own forecast (not a fixed timetable) | Later data hidden; warning checked against what happened |
| 12 | Repeat on everyday running data only | Scores compared: cheap vs expensive data |
| 13 | Remaining life and cost: hours to a voltage limit, kWh per kg, best time to replace the stack | Numbers tie to the voltage results |
| 14 | Chemistry cross-check: start vs 13,600 h and later | Each chemistry signal compared with the electrical story |
| 15 | Second dataset, same method, kept separate | Scores reported per dataset, never pooled |

## Hard limits

- No neural networks.
- No fit may use data after its cut-off. A test must prove it.
- Every cut-off is applied to `available_at` (the time a reading or split is final: the first raw row, of any technique, after its hold and EIS in the run they come from; each label is read from its first physical run, so a later repeat never changes it), never to `t` (the time of the voltage hold, minutes earlier). `tests/test_no_peeking.py` proves it for steps 2 to 5 and the step 7 and 8 forecasts (V, the parts and the split forecast), both ways (no row too many, none missing), also at stress cut-offs inside sweeps, gaps and check-ups. A curve is split only once its run is over (`run_over`).
- A forecast at a cut-off uses only the rows of `forecast_input.parquet` for that cut-off (step 5: the `curves_80.parquet` parts, with temperature slopes from data before the cut-off only, on the recovered level, with R̂ from pairs before the cut-off only, and the event flags as known at the cut-off). The event flags in `curves.parquet` and `curves_t.parquet` are hindsight (all data): for description and scoring only.
- Chemistry data: cross-check only.
- Never mix datasets.
- Scoring only up to 13,600 h.

## Folder layout

- `TEST_RULES.md` the approved step 6 test rules (cut-offs, models, scoring, alarm, look-ahead warning, no-peeking tests, second dataset); steps 7 to 15 follow them.
- `notes/` handover notes. Read `notes/handover_2026-12-16.md` before step 2.
- `data/raw_parts/` the raw data file in five pieces (GitHub refuses files over 100 MB); `python -m pemwe.get_data` rebuilds it.
- `src/pemwe/` the code. `tests/` pytest tests. `figures/` the plots (PDF and PNG, in git; `python -m pemwe.plots`). `data/raw/` input files (not in git). `data/processed/` outputs (not in git).
- Note: in exploration the −Im(Z) column was called `ImZ`; in the project it is `neg_ImZ`.
- `analysis/` read-only scripts behind numbers in DECISIONS.md (Data notes); each says what it prints. Not imported by the code.
- `exploration/` scripts from the first look at the data, made in a chat before this project. They are untested and for reference only (column names, how the HFR was read). Do not import from them; rebuild each piece properly in its step.

## Commands

- Set up once: `python -m venv .venv`, activate it, then `pip install -r requirements.txt` and `pip install -e .`
- After a fresh clone, rebuild the raw data file from its pieces: `python -m pemwe.get_data` (joins `data/raw_parts/` into `data/raw/`, checks the fingerprint)
- Step 1, build the full table: `python -m pemwe.load` (about 15 s; writes `data/processed/ec.parquet`)
- Step 2, one reading per check-up step: `python -m pemwe.checkup` (a few seconds; writes `data/processed/checkup.parquet`)
- Step 3, the voltage split: `python -m pemwe.split` (under 1 s; writes `data/processed/split.parquet`, and `split_3c.parquet` with the three-cycle catalyst part)
- Step 4a and 4b, clean window, event and temperature flags: `python -m pemwe.flags` (about 1 s; writes `data/processed/curves.parquet`, `events.parquet` and `flags_at.parquet`, the event flags as known at each cut-off)
- Step 4c, the temperature effect: `python -m pemwe.temperature` (under 1 s; writes `data/processed/curves_t.parquet`, `t_slopes.parquet` and `curves_80.parquet`)
- Step 5, recovery after start-stop: `python -m pemwe.recovery` (under 1 s; writes `data/processed/recovery.parquet` and `forecast_input.parquet`)
- Step 7a, the truth for scoring: `python -m pemwe.score` (under 1 s; writes `data/processed/truth.parquet`, one row per technique 5 check-up, and prints the noise floor)
- Steps 7b and 7c, the four forecast models and their forecasts: `python -m pemwe.forecast` (under 1 s; after `python -m pemwe.score`; writes `data/processed/forecast_fits.parquet` and `forecasts.parquet`, the forecasts of V and the parts (step 8a: resistance, catalyst_rest, catalyst_3c) with the 90 % band at every truth check-up after each cut-off, and the split forecast of V (step 8b: part V, model split, no band))
- Step 7d, the scores: `python -m pemwe.score --forecasts` (under 1 s; after `python -m pemwe.forecast`; writes `data/processed/scores.parquet`, `scores_by_horizon.parquet` and `split_diagnostics.parquet`, the split forecast's bias, RMSE and per-1,000 h errors, which R6 does not score)
- Step 8c, the main comparison and the miss by part: `python -m pemwe.compare` (under 1 s; after `python -m pemwe.score --forecasts`; writes `data/processed/comparison.parquet` and `miss_by_part.parquet`)
- Plots after step 8: `python -m pemwe.plots` (a few seconds; after `python -m pemwe.compare`; writes `figures/fig1_v_forecasts`, `fig2_part_forecasts`, `fig3_miss_by_part` and `fig6_band_coverage`, each as PDF and PNG; the same colour for each model in every plot, `plots.MODEL_COLOURS`)
- Run the tests: `python -m pytest` (each full-data test is skipped until the step it checks has been run)
