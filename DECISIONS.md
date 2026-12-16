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
| Earlier | Scoring only up to 13,600 h. Cut-offs at 1,000, 2,000 and 5,000 h. No neural networks. Chemistry for cross-checks only. Datasets never mixed. Test rules fixed before any forecast (step 6). |

## Open

- Is the goal above right? Vadi to confirm, also with Prof. Kriechbaumer.

## Status

| Step | Status |
| --- | --- |
| 0 Set up the project | Done |
| 1 Load the raw data file | Done: 10,152,317 rows, loops 0 to 409, 0.003 to 21,689.035 h, techniques 1 to 5 |
| 2 Pick one reading per check-up step | To rebuild here (done on the laptop, not transferred; see notes/handover_2026-12-16.md) |
| 3 to 15 | Not started |

## Next step

Rebuild step 2 from notes/handover_2026-12-16.md and match its numbers. Then propose step 3 (plan first, wait for Vadi's OK).
