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
| Earlier | Scoring only up to 13,600 h. Cut-offs at 1,000, 2,000 and 5,000 h. No neural networks. Chemistry for cross-checks only. Datasets never mixed. Test rules fixed before any forecast (step 6). |

## Open

- Is the goal above right? Vadi to confirm, also with Prof. Kriechbaumer.

## Status

| Step | Status |
| --- | --- |
| 0 Set up the project | Done |
| 1 to 15 | Not started |

## Next step

Step 1: load the raw data file. Test: 10,152,317 rows; loops 0 to 409; time 0 to 21,689 h. Confirm the column units against the documentation.
