# Step 6: test rules

**Status: DRAFT, waiting for Vadi's OK.** Nothing from step 7 on is built or run before Vadi approves these rules. After approval, a rule changes only as R13 says.

How to read this: the rules are numbered R1 to R13. Where a choice is Vadi's, it is marked **Decision Dn**, with Claude's recommendation and confidence. All decisions are listed at the end.

## R1. What this dataset can prove (note b)

Vadi's note (b), word for word: "the temperature and three-cycle choices were made after seeing later data, so we describe this dataset as development evidence and use the second dataset (step 15) as the untouched confirmatory test."

- Choices made after seeing data from later than 5,000 h:
  - the constant-1.18 V split as the main version (step 4c, slopes up to 13,600 h);
  - the cold-spell windows (step 4b);
  - the three-cycle catalyst part (step 4d, noise after about 4,640 h);
  - the recovery rules (step 5);
  - these rules themselves, written knowing that the HFR rises and the catalyst part turns noisy after about 4,500 h.
- So the no-peeking tests prove that the code uses no later data. They do not prove that the choices were made blind.
- All results on this dataset are reported as development evidence. The confirmatory test is the second dataset (R12).

## R2. Cut-offs and what a forecast may use

- Forecast cut-offs: 1,000, 2,000 and 5,000 h (`config.CUTOFFS_H`), applied to `available_at`, never to `t`.
- A forecast at a cut-off uses only the `forecast_input.parquet` rows of that cut-off (hard limit). That means both techniques and all three cycles, with technique 3 shifted to the recovered level, parts at 80 °C with that cut-off's slopes, and R̂ from pairs before it.
- The fit leaves out curves with `event_overlap` or `first_after_event` as known at the cut-off (the flags in `forecast_input`).
- Curves with low R² stay in (Vadi, step 4: flag only).
- No cold spell lies before 5,000 h, so the cold-spell flags play no part in the forecasts at the three cut-offs.
- Time axis: `t` (the time of the 3 A/cm² hold), in hours.

## R3. What is forecast (proposal 1)

Vadi's proposal after step 4d, word for word: "forecast catalyst + rest as one part, next to resistance (it is stable: 1.1 to 1.4 mV loop to loop in every period). Report the catalyst part on its own from a Tafel line fitted on the mean of the three cycles of each check-up, with a warning about its noise (still 6.8 to 9.6 mV loop to loop after 5,000 h, against 1.4 to 2.2 mV before)."

So:

- **Main parts:**
  - resistance (i × HFR at 3 A/cm², in mV);
  - catalyst + rest (in mV).
  - The total voltage from the parts is V = 1.18 V + resistance + (catalyst + rest).
- **Catalyst part on its own:** `catalyst_3c`, forecast and scored in the same way, always shown with the noise warning above.
  - It is not part of the sum.
  - It never names the ageing part in the alarm (R7).
- **HFR** (mΩ·cm²): shown for description only.

## R4. Models (steps 7 and 8)

- **Step 7 baseline:** a straight line in `t` through the total voltage V of the forecast input.
- **Step 8:** the same straight line for each part. The forecast of V from the parts is their sum.
- **Reference ("no ageing"):** a flat line, the mean over the last 500 h before the cut-off. It is scored next to the straight line for every part.
- **How the line is fitted:**
  - ordinary least squares, every curve weighted equally;
  - standard errors clustered by loop, as in step 4c (the curves of one loop are not independent).
- No neural networks. A model added after any score has been seen is reported as added afterwards.
- The HFR falls until about 1,500 h, so a straight line through data up to 1,000 h will point downwards for resistance. That is not a bug to fix: it is part of what a short test misses.

**Decision D2:** only these two models (recommended, medium confidence), or add a third (for example a straight line through the last half of the data before the cut-off, which skips the early HFR fall).

## R5. Error band

- **The band:** 90 % around each forecast, ± 1.645 × √(se_line(t)² + s²).
  - se_line(t) is the clustered standard error of the line at time t.
  - s is the scatter of the check-up means around the line before the cut-off: residuals averaged per check-up, the same unit as the scoring in R6.
- **Its limit:** the band assumes that the trend stays a straight line, so it will not cover a change of trend.
  - Its coverage is measured (R6).
  - Low coverage after a trend change is a finding, not a reason to widen the band afterwards.

**Decision D3:** 90 % (recommended, medium confidence) or 95 %.

## R6. Scoring (steps 7 and 8)

- **Window:** from the cut-off to 13,600 h only (hard limit). After 13,600 h: description only, no scores.
- **Truth:** technique 5 check-ups.
  - They are already on the recovered level, so no R̂ is needed.
  - Each check-up is the mean of its three curves, with parts at 80 °C as in the `forecast_input` rows of the 13,600 h block (hindsight is allowed for scoring).
  - A check-up is left out if any of its curves has a final (hindsight) flag in `curves.parquet`: `event_overlap`, `first_after_event` or `T_unreliable`. Low R² stays.
  - Only check-ups not used in the fit (available_at at or after the cut-off) and in the clean window are scored.
  - On this data: 259 technique 5 check-ups in the clean window, all with three split curves. 49 of their curves carry a hindsight event or temperature flag.
- **Scores**, for each cut-off, part and model (error = forecast − truth, in mV):
  1. bias (mean error), MAE and RMSE over the whole window;
  2. the same per 1,000 h after the cut-off (how the error grows with distance);
  3. end miss: the mean error over the truth check-ups from 12,600 to 13,600 h (what the short test misses at the end of the clean window);
  4. band coverage (the share of truth check-ups inside the band) and mean band width;
  5. useful until: the first time three truth check-ups in a row lie outside the band.
- **Main comparison:** V from the parts against the step 7 baseline, by MAE and end miss, and which part carries the miss.
- **Noise floor:** shown next to the scores, per part, as the scatter of the truth check-ups (standard deviation of loop-to-loop differences / √2). An error near the floor cannot be beaten.
- **No reruns:** a forecast is not rerun after its scores have been seen, except to fix a bug. Then the scores before and after the fix are both logged in DECISIONS.md.

**Decision D1:** this truth (recommended, medium confidence), or all curves of both techniques (technique 3 shifted with the 13,600 h R̂).

## R7. Alarm (step 9)

**When it runs:** at every check-up from 1,000 to 13,600 h, once all three curves of the check-up are final (the latest `available_at` of the three, as for the three-cycle values).
- On this data that is about 480 check-ups: 483 check-ups have a curve that becomes final in that time.
- A check-up without three split curves is left out (count reported).

**What it knows:** only what is known at that time. Steps 2 to 5 are rerun with that time as the cut-off: readings, splits, event flags as known then, and temperature slopes and R̂ from pairs before then. Today these run only at the four cut-offs: `flags.flags_at` already takes any one cut-off and `temperature.slopes_table` any list of cut-offs, while `flags.build_curves` uses the fixed list.

**Which curves it uses** (all decided in real time):
- left out: a curve with `event_overlap` or `first_after_event` as known then;
- left out: a curve that becomes final while an event is pending (documented, no gap seen yet, less than 30 h ago);
- a curve with a failed temperature sensor (R8) keeps its V and HFR. Its temperature is replaced as in step 4c (the median of the same step in the last 5 reliable loops). A "sensor" note is logged, never an ageing alarm;
- low R²: kept.

A check-up's value is the mean over its usable curves, per part.

**Decision D7:** leave out curves during a pending event (recommended, medium confidence), or hold them until the event is resolved.

**Detector**, per part: resistance, catalyst + rest, and total V. `catalyst_3c` runs only as a side signal, with the noise warning.
- **Current line:** the straight line of R4, at first the one from the 1,000 h cut-off.
- **Each new check-up:** z = (value − line at its t) / s, with s from R5.
- **Two one-sided CUSUM sums:**
  - up: S⁺ = max(0, S⁺ + z − k);
  - down: S⁻ = max(0, S⁻ − z − k);
  - the alarm fires when one of them passes h;
  - k = 0.5 and h = 5, a common textbook setting for a shift of about one standard deviation (TODO: check and cite the source in step 9).
- **On an alarm:** log the time, part and direction. The estimated start of the change is the last check-up where that sum was 0.
- **Name the part:** the part that fired (resistance or catalyst + rest).
  - If both fire at the same check-up, name both, the larger S/h first.
  - If only V fires: "total voltage, part unclear".
- **Update the forecast:** once there are at least 10 check-ups after the estimated start, refit the line on them, reset the sums and go on. Until then that part has no current forecast ("updating").

**Decision D4:** these settings (recommended, low to medium confidence: the check-up values are not independent, which can raise false alarms; step 9 reports how many).

**Scoring** (the step 9 test: detection delay and false alarms, for resistance and for total voltage; catalyst + rest is reported as well):
- **Reference change times:** fixed before the alarm runs, in hindsight, from the truth of R6 over 0 to 13,600 h.
  - The difficulty (Data notes, step 4d): the HFR rise has no sharp start. A flat-then-straight fit gives about 3,400 h (3,050 to 3,730 h), a flat-then-curved fit 2,000 h or earlier, and by eye it is about 4,500 h.
  - Proposal: a continuous broken line with up to three pieces, the number of pieces chosen by BIC, with a confidence interval for each break time (bootstrap over loops). For resistance the results are also shown against 3,400 h and 4,500 h.
- **Detection delay:** the first alarm in the matching direction after the reference break, minus the break time.
- **False alarms:** an alarm counts as false if no reference break of that part, in that direction, lies within the 2,000 h before it. Reported per 10,000 h.
- **Noise onset** (an observation from the Data notes, step 4d): the onset of the catalyst-part noise is checked as a possible early warning. The signal is the rolling standard deviation over 9 loops of the catalyst-part changes passing twice its level at 1,000 h. It is reported as an observation only, never as an alarm, because it was found by looking at all the data.

**Decision D5:** this reference rule (recommended, low confidence: the change is slow, so any reference date is a convention).

## R8. Sensor-failure rule (note a)

Vadi's note (a), word for word: "the cold-spell flags are retrospective cleaning, so the alarm in steps 9–11 needs a sensor-failure rule that works in real time".

- **Hindsight flags stay out:** the cold-spell windows (`config.COLD_SPELLS_H`) and `T_unreliable` are hindsight. They are used for description and scoring only, never by steps 9 to 11.
- **Real-time rule,** per curve, at its 3 A/cm² step:
  - **Suspect:** its temperature differs by more than 10 K from the median of the same curve type over the last 5 loops that were not suspect.
  - **Sensor failure:** a suspect curve where V and HFR both move by less than half of what the temperature slopes known then predict for that difference. Otherwise it is a real temperature change, and the curve is used as measured, with its correction.
  - **No clear slope yet:** if no clear V or HFR slope is known at that time, a suspect curve counts as a sensor failure.
- **Checked in step 9 against the known cases:**
  - it must call the three cold spells sensor failures (example: technique 5, loop 154, T about 33 K low, HFR and V unchanged);
  - it must call loops 141 to 142 real (11 K low; HFR +0.8 to +1.5 mΩ·cm², predicted 1.3; V +5.8 to +8.1 mV, predicted 6.5 to 6.7).
- These starting values were chosen knowing these cases (note b).

**Decision D6:** these starting values, 10 K and half (recommended, low confidence until step 9 checks them).

## R9. Follow-up checks (step 10)

- **The table:** the part named by the alarm → a suggested check. Examples from the step list: platinum → coating, iridium → catalyst, fluoride or hydrogen leakage → membrane.
  - Every row cites at least one published source.
  - Every row says "from published work, not proven by this data".
- **Vadi's step 4d observation** (the catalyst noise starts near the HFR rise) may lead to a suggestion only if published evidence supports it. It is labelled the same way.
- **Chemistry data:** for cross-checks only (step 14), never an alarm input.
- **Approval:** the table is written in step 10 and approved by Vadi before it is used.

## R10. Look-ahead warning (step 11)

- **The warning:** at every check-up (the times of R7), the current forecast of the total voltage (from the parts, after any updates) gives the time it will reach a limit L. A warning is issued if that time is within the next H hours.
- **Scoring,** in hindsight:
  - the truth (R6) has reached L at the first of three truth check-ups in a row above L;
  - a warning is right if that happens within H hours after it;
  - reported: correct and false warnings, the lead time of the first correct warning, and missed crossings.

**Decision D8:** L and H.
- L should match the voltage limit of step 13.
- In the clean window V at 3 A/cm² goes from about 1.919 to 2.000 V, so a limit that is not reached before 13,600 h cannot be scored. Choosing L with this knowledge is development evidence (note b).
- Suggested H: 1,000 h (about 20 loops).
- No recommendation for L from Claude: it is a choice about what matters to an operator.

## R11. No-peeking tests for steps 7 to 11

**Steps 7 and 8:** `tests/test_no_peeking.py` also compares the forecasts and bands, at all of its cut-offs (a forecast can be made at any cut-off), both ways, as now.

**Steps 9 to 11:** the alarm runs at every check-up, so a few cut-offs are not enough.
- **The sample:** 50 cut-offs between 1,000 and 13,600 h, drawn once at random with a fixed seed. They are saved in a file under `tests/` and committed before any step 9 code, so the sample cannot be tuned.
  - 25 just after a check-up becomes final (its latest `available_at` + 1 s): the alarm's normal decision times;
  - 5 just before one (− 1 s): that check-up must not be used yet;
  - 10 inside a check-up (cycle 0 final, cycle 2 not; some of them inside a sweep);
  - 10 at special times:
    - inside each cold spell (the sensor rule must work without the hindsight flags);
    - during an open or pending event (the documented events in the clean window: 2,344, 5,057, 5,609, 5,704, 7,009, 7,742, 9,764, 11,891, 12,115 and 13,145 h);
    - just after a restart.
  - Plus the 10 fixed cut-offs already in the test.
- **What is compared:** for each cut-off c, steps 2 to 11 run on the raw rows before c, and the result is compared with the full run's log up to c:
  - the check-ups used and left out, and why;
  - each alarm (time, part, direction, estimated start);
  - the current lines and bands;
  - the sensor notes and the look-ahead warnings.
  - Both ways, exactly equal.
- **Planted leaks:** each must fail at least one cut-off. The code is restored afterwards, and which cut-offs caught which leak goes in DECISIONS.md.
  1. the alarm uses `T_unreliable` or the cold-spell windows;
  2. it uses the hindsight event flags;
  3. it uses the 13,600 h slopes or R̂ at every check-up;
  4. a refit after an alarm uses check-ups after the decision time;
  5. a check-up is used before all three of its curves are final.
- **Run time:** unknown until step 9 exists.
  - Today steps 2 to 5 take about 1 to 3 s per cut-off in `test_no_peeking`.
  - But the alarm replays every check-up before its cut-off, so a cut-off near 13,600 h replays about 480 check-ups.
  - Proposal: a "slow" test, run before every commit of steps 9 to 11 and at the end. The normal `python -m pytest` runs 5 of the 50, so it stays fast.
  - If the 50 take longer than about 15 min, the step 9 code first gets faster (for example, by updating the slopes and R̂ check-up by check-up instead of recomputing them), and Vadi is told the run time.

**Decision D9:** this sample and split (recommended, medium confidence).

## R12. Second dataset (step 15)

- **Its role:** note (b) above. It is the untouched confirmatory test.
- **Freeze first:** before step 15, all code and parameters are frozen and tagged in git. The tag goes in DECISIONS.md.
- **What may be adapted:** only the loader (file format, column names, units).
- **Its settings:** its cut-offs, clean window and events come from its documentation, fixed before its voltage is looked at.
- **Hands off its data:** nothing beyond the format check is looked at before the frozen method has produced its scores.
- **If the method does not fit:** if it does not fit that cell's test routine (for example, no check-ups with EIS), that is reported. The method is not redesigned on it.
- **Reporting:** scores per dataset, never pooled (hard limit).
- TODO (Vadi): which dataset.

**Decision D10:** name the second dataset.

## R13. Changing these rules

After Vadi's approval, a rule changes only with a DECISIONS.md row: the date, the reason, and whether any score had been seen. If one had, the results under both rules are reported.

## Decisions for Vadi

| # | Decision | Claude's recommendation | Confidence |
| --- | --- | --- | --- |
| D1 | Truth for scoring (R6) | Technique 5 check-up means, 13,600 h version, hindsight-flagged check-ups left out | medium |
| D2 | Models (R4) | Straight line (main) and flat line (reference) only | medium |
| D3 | Error band (R5) | 90 % | medium |
| D4 | Alarm settings (R7) | Per check-up; CUSUM k = 0.5, h = 5; refit after 10 check-ups | low to medium |
| D5 | Reference change times (R7) | Broken line with up to three pieces (BIC), also shown against 3,400 and 4,500 h | low |
| D6 | Sensor-failure rule (R8) | Suspect above 10 K; sensor failure if V and HFR move less than half the predicted change | low until checked |
| D7 | Curves during a pending event (R7) | Leave out | medium |
| D8 | Look-ahead limit L and horizon H (R10) | L: Vadi's choice, the same as step 13; H 1,000 h | — |
| D9 | No-peeking sample for steps 9 to 11 (R11) | 50 cut-offs as listed, slow test, 5 in the normal run | medium |
| D10 | Second dataset (R12) | TODO: Vadi names it | — |
