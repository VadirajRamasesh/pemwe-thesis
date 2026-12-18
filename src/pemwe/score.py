"""Step 7a: the truth for scoring (TEST_RULES.md, R6), and the noise floor.

Run it with:  python -m pemwe.score
It reads forecast_input.parquet (step 5) and curves.parquet (steps 4a and 4b), and writes truth.parquet:
- One row per technique 5 check-up in the clean window, from the 13,600 h block of forecast_input: parts at 80 °C
  with the slopes of all clean-window data (hindsight is allowed for scoring). Technique 5 is on the recovered
  level as measured, so no r_hat is needed.
- V and each scored part = the mean of the check-up's three curves (cycles 0, 1, 2); t = the mean t of the three
  (forecasts are evaluated there); available_at_first and available_at = the earliest and the latest available_at
  of the three. A check-up is "not used in the fit" at a cut-off if available_at_first is at or after it.
- use = False if the check-up does not have all three curves, or if any of its curves has a final (hindsight)
  flag in curves.parquet: event_overlap, first_after_event or T_unreliable. Low R² stays (Vadi, step 4: flag only).
Values in V, as in forecast_input; printouts in mV.
"""
import numpy as np
import pandas as pd

from pemwe import config, split

CURVE = split.CURVE
CHECKUP = ["tech", "loop"]
PARTS = ["V", "resistance", "catalyst_rest", "catalyst_3c"]  # R6: V and the parts that are scored
FLAGS = ["event_overlap", "first_after_event", "T_unreliable"]  # R6: final flags that leave a check-up out


def truth_table(forecast_input: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """One row per technique 5 check-up of the 13,600 h block: the mean of its curves, and whether it is used."""
    d = forecast_input[(forecast_input["cutoff_h"] == config.T_CLEAN_MAX_H) & (forecast_input["tech"] == 5)]
    d = d[CURVE + ["t", "available_at"] + PARTS].merge(curves[CURVE + FLAGS], on=CURVE, how="left",
                                                       validate="one_to_one")
    if d[FLAGS].isna().any().any():
        raise ValueError("a forecast_input curve is missing from curves.parquet")
    out = d.groupby(CHECKUP).agg(
        n_curves=("cyc", "nunique"), t=("t", "mean"), available_at_first=("available_at", "min"),
        available_at=("available_at", "max"), **{p: (p, "mean") for p in PARTS},
        **{f: (f, lambda s: bool(s.astype(bool).any())) for f in FLAGS},
    ).reset_index()
    out["use"] = (out["n_curves"] == 3) & ~out[FLAGS].any(axis=1)
    return out


def noise_floor(truth: pd.DataFrame, part: str, from_h: float = 0.0) -> float:
    """The scatter of the truth check-ups (R6): standard deviation of the differences between consecutive loops,
    divided by sqrt(2), since each difference carries the noise of two check-ups. Only used check-ups not used in
    a fit at from_h (available_at_first at or after it), and only pairs of loops k and k + 1 that are both used."""
    d = truth[truth["use"] & (truth["available_at_first"] >= from_h)].dropna(subset=[part])
    d = d.set_index("loop")[part].sort_index()
    diff = d.diff()[d.index.to_series().diff() == 1]
    return float(diff.std(ddof=1) / np.sqrt(2)) if len(diff) > 1 else np.nan


def main() -> None:
    print("Reading the outputs of steps 4 and 5 ...")
    forecast_input = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    curves = pd.read_parquet(config.CURVES_PARQUET)
    truth = truth_table(forecast_input, curves)
    truth.to_parquet(config.TRUTH_PARQUET, index=False)

    print(f"Technique 5 check-ups in the clean window: {len(truth)}; with all three curves: "
          f"{int((truth['n_curves'] == 3).sum())}; used: {int(truth['use'].sum())}")
    for f in FLAGS:
        print(f"  left out, a curve with {f}: {int(truth[f].sum())}")
    rows = []
    for from_h in [0.0] + config.CUTOFFS_H:
        n = int((truth["use"] & (truth["available_at_first"] >= from_h)).sum())
        rows.append({"from_h": from_h, "check-ups": n,
                     **{p: 1000 * noise_floor(truth, p, from_h) for p in PARTS}})
    print("Noise floor (mV): scatter of the used truth check-ups from each cut-off on "
          "(loop-to-loop differences / sqrt 2):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"Saved: {config.TRUTH_PARQUET}")


if __name__ == "__main__":
    main()
