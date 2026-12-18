# PEMWE degradation thesis

Which part of a PEM water electrolysis cell ages, and how early can we tell? Analysis of the open Leibniz University Hannover single-cell dataset (about 21,700 h).

## Set up

1. `python -m venv .venv`, then activate it (Windows: `.venv\Scripts\activate`; Mac/Linux: `source .venv/bin/activate`).
2. `pip install -r requirements.txt`, then `pip install -e .`
3. `python -m pemwe.get_data` (rebuilds the raw data file from `data/raw_parts/`). The analytical dataset is not in the repository yet.
4. `python -m pemwe.load` (step 1: builds the full data table)
5. `python -m pemwe.checkup` (step 2: one reading per check-up step), then `python -m pemwe.split` (step 3: the voltage split), then `python -m pemwe.flags` (steps 4a and 4b: clean window, event and temperature flags), then `python -m pemwe.temperature` (step 4c: the temperature effect), then `python -m pemwe.recovery` (step 5: recovery after start-stop and the forecast input), then `python -m pemwe.score` (step 7a: the truth for scoring), then `python -m pemwe.forecast` (steps 7b and 7c: the four forecast models and the forecasts of V), then `python -m pemwe.score --forecasts` (step 7d: the scores), then `python -m pemwe.compare` (step 8c: the main comparison and the miss by part), then `python -m pemwe.plots` (the plots in figures/)
6. `python -m pytest`

Working rules, data facts and the step plan: `CLAUDE.md`. Progress and decisions: `DECISIONS.md`.
