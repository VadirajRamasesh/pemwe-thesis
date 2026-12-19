"""Step 7a: the truth for scoring (TEST_RULES.md, R6) and the noise floor; step 7d: the scores of the forecasts.

Run it with:  python -m pemwe.score              (7a, before python -m pemwe.forecast)
              python -m pemwe.score --forecasts  (7d, after python -m pemwe.forecast)
7a reads forecast_input.parquet (step 5) and curves.parquet (steps 4a and 4b), and writes truth.parquet:
- One row per technique 5 check-up in the clean window, from the 13,600 h block of forecast_input: parts at 80 °C
  with the slopes of all clean-window data (hindsight is allowed for scoring). Technique 5 is on the recovered
  level as measured, so no r_hat is needed.
- V and each scored part = the mean of the check-up's three curves (cycles 0, 1, 2); t = the mean t of the three
  (forecasts are evaluated there); available_at_first and available_at = the earliest and the latest available_at
  of the three. A check-up is "not used in the fit" at a cut-off if available_at_first is at or after it.
- use = False if the check-up does not have all three curves, or if any of its curves has a final (hindsight)
  flag in curves.parquet: event_overlap, first_after_event or T_unreliable. Low R² stays (Vadi, step 4: flag only).
- catalyst_3c_note: the noise warning of the catalyst_3c column (R3), on every row.
Values in V, as in forecast_input; printouts in mV.

7d reads truth.parquet and forecasts.parquet (step 7c) and scores every forecast against the used truth check-ups
it was made for (R6; error = forecast - truth, in mV). It stops with an error if a used truth check-up became
available at or after 13,600 h (Codex review of steps 5b to 8, fix 2).
- scores.parquet, one row per cut-off, part and model (step 8a: V, resistance, catalyst_rest and catalyst_3c, the
  last always with its noise warning in the column note; TEST_RULES.md, R3): n, bias (mean error), MAE, RMSE; end miss (mean error over
  the check-ups with t from 12,600 to 13,600 h); band coverage (share of check-ups inside the band) and mean band
  width (high - low); useful until (t of the first of three used check-ups in a row outside the band; empty if
  that never happens); the noise floor of that part from the cut-off on.
- scores_by_horizon.parquet: n, bias, MAE and RMSE per 1,000 h after the cut-off (by the check-up's mean t), with
  the same note.
- The split forecast (step 8b) is scored by MAE and end miss only (R6): in scores.parquet its bias and RMSE are
  empty, with a note; its bias, RMSE and per-1,000 h rows are in split_diagnostics.parquet, each row labelled
  "diagnostic, not a score (R6)" (Codex review of steps 5b to 8, fix 5).
"""
import argparse
import sys

import numpy as np
import pandas as pd

from pemwe import config, split

CURVE = split.CURVE
CHECKUP = ["tech", "loop"]
PARTS = ["V", "resistance", "catalyst_rest", "catalyst_3c"]  # R6: V and the parts that are scored
FLAGS = ["event_overlap", "first_after_event", "T_unreliable"]  # R6: final flags that leave a check-up out
CATALYST_3C_WARNING = ("catalyst part on its own: noisy after about 4,640 h, loop to loop 6.8 to 9.6 mV, "
                       "against 1.4 to 2.2 mV before")  # TEST_RULES.md, R3 (Vadi's proposal after step 4d)
END_FROM_H = 12_600.0  # R6: the end miss is the mean error over the last 1,000 h of the clean window
SPLIT_MODEL = "split"  # step 8b: R6 scores the split forecast by MAE and end miss only
SPLIT_NOTE = ("R6: scored by MAE and end miss only; its bias, RMSE and per-1,000 h errors are diagnostics "
              "(split_diagnostics.parquet)")
DIAGNOSTIC_NOTE = "diagnostic, not a score (R6)"
DIAGNOSTIC_COLUMNS = ["cutoff_h", "part", "model", "kind", "from_h", "to_h", "n", "bias_mV", "mae_mV", "rmse_mV"]
HORIZON_BIN_H = 1_000.0


def catalyst_3c_note(parts) -> list:
    """The R3 noise warning for each catalyst_3c row, empty for the other parts (Codex review of steps 5b to 8,
    fix 7: the warning goes with every output that shows catalyst_3c)."""
    return [CATALYST_3C_WARNING if p == "catalyst_3c" else "" for p in parts]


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
    out["catalyst_3c_note"] = CATALYST_3C_WARNING  # R3 (fix 7): the catalyst_3c column is noisy
    return out


def used_truth(truth: pd.DataFrame) -> pd.DataFrame:
    """The used truth check-ups. The scorer checks them itself (Codex review of steps 5b to 8, fix 2): an error if
    one became available at or after 13,600 h (available_at, the latest of its three curves; also if missing)."""
    d = truth[truth["use"]]
    late = ~(d["available_at"] < config.T_CLEAN_MAX_H)
    if late.any():
        raise ValueError(f"{int(late.sum())} used truth check-ups became available at or after "
                         f"{config.T_CLEAN_MAX_H:,.0f} h")
    return d


def noise_floor(truth: pd.DataFrame, part: str, from_h: float = 0.0) -> float:
    """The scatter of the truth check-ups (R6): standard deviation of the differences between consecutive loops,
    divided by sqrt(2), since each difference carries the noise of two check-ups. Only used check-ups not used in
    a fit at from_h (available_at_first at or after it), and only pairs of loops k and k + 1 that are both used."""
    d = used_truth(truth)
    d = d[d["available_at_first"] >= from_h].dropna(subset=[part])
    d = d.set_index("loop")[part].sort_index()
    diff = d.diff()[d.index.to_series().diff() == 1]
    return float(diff.std(ddof=1) / np.sqrt(2)) if len(diff) > 1 else np.nan


def errors(forecasts: pd.DataFrame, truth: pd.DataFrame, part: str) -> pd.DataFrame:
    """The forecasts of one part next to the used truth check-ups they were made for: error = forecast - truth (V),
    and whether the truth lies outside the band."""
    tr = used_truth(truth)[CHECKUP + ["t", part]].rename(columns={"t": "t_truth", part: "truth"})
    d = forecasts[(forecasts["part"] == part) & forecasts["forecast"].notna()]
    d = d.merge(tr, on=CHECKUP, how="inner", validate="many_to_one")
    if not np.allclose(d["t"], d["t_truth"]):
        raise ValueError("a forecast is not at its truth check-up's time")
    d = d.drop(columns="t_truth").dropna(subset=["truth"])
    d["error"] = d["forecast"] - d["truth"]
    d["outside"] = (d["truth"] < d["low"]) | (d["truth"] > d["high"])
    return d


def useful_until(g: pd.DataFrame) -> float:
    """t of the first of three check-ups in a row (sorted by t) outside the band; NaN if that never happens."""
    g = g.sort_values("t")
    out = g["outside"].to_numpy()
    start = np.flatnonzero(out[:-2] & out[1:-1] & out[2:]) if len(out) >= 3 else np.array([], dtype=int)
    return float(g["t"].iloc[start[0]]) if len(start) else np.nan


def _errors_mv(e: pd.Series) -> dict:
    e = 1000 * e
    return {"n": len(e), "bias_mV": e.mean(), "mae_mV": e.abs().mean(), "rmse_mV": float(np.sqrt((e ** 2).mean()))}


def score_tables(err: pd.DataFrame, truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """R6 scores 1 to 5 for every cut-off, part and model (err from errors(), any number of parts), the scores per
    1,000 h, and the split forecast's diagnostics (its bias, RMSE and per-1,000 h rows, which R6 does not score)."""
    rows, by_h = [], []
    for (cutoff_h, part, model), g in err.groupby(["cutoff_h", "part", "model"], sort=False):
        end = g[(g["t"] >= END_FROM_H) & (g["t"] < config.T_CLEAN_MAX_H)]
        has_band = g["low"].notna() & g["high"].notna()
        if has_band.any() and not has_band.all():
            raise ValueError("some forecasts of one model have a band, some not")
        band = bool(has_band.all())  # no band (the split forecast, step 8b): coverage, width and useful until are NaN
        rows.append({"cutoff_h": cutoff_h, "part": part, "model": model, **_errors_mv(g["error"]),
                     "end_miss_mV": 1000 * end["error"].mean() if len(end) else np.nan, "n_end": len(end),
                     "coverage": 1 - g["outside"].mean() if band else np.nan,
                     "band_width_mV": 1000 * (g["high"] - g["low"]).mean() if band else np.nan,
                     "useful_until_h": useful_until(g) if band else np.nan,
                     "noise_floor_mV": 1000 * noise_floor(truth, part, cutoff_h),
                     "note": CATALYST_3C_WARNING if part == "catalyst_3c" else ""})
        h = (g["t"] - cutoff_h) // HORIZON_BIN_H * HORIZON_BIN_H
        for start, gh in g.groupby(h):
            by_h.append({"cutoff_h": cutoff_h, "part": part, "model": model, "from_h": start,
                         "to_h": start + HORIZON_BIN_H, **_errors_mv(gh["error"]),
                         "note": CATALYST_3C_WARNING if part == "catalyst_3c" else ""})
    return split_off_diagnostics(pd.DataFrame(rows), pd.DataFrame(by_h))


def split_off_diagnostics(scores: pd.DataFrame, by_h: pd.DataFrame):
    """Move the split forecast's bias, RMSE and per-1,000 h rows out of the scores into the diagnostics (R6)."""
    if scores.empty:
        return scores, by_h, pd.DataFrame(columns=DIAGNOSTIC_COLUMNS + ["note"])
    is_split = scores["model"] == SPLIT_MODEL
    overall = scores.loc[is_split, ["cutoff_h", "part", "model", "n", "bias_mV", "rmse_mV"]].assign(kind="overall")
    per_h = by_h[by_h["model"] == SPLIT_MODEL].assign(kind="per_1000_h")
    diagnostics = pd.concat([overall, per_h], ignore_index=True).reindex(columns=DIAGNOSTIC_COLUMNS)
    scores = scores.copy()
    scores.loc[is_split, ["bias_mV", "rmse_mV"]] = np.nan
    scores.loc[is_split, "note"] = SPLIT_NOTE
    return scores, by_h[by_h["model"] != SPLIT_MODEL].reset_index(drop=True), diagnostics.assign(note=DIAGNOSTIC_NOTE)


def main_scores() -> None:
    print("Reading truth.parquet (step 7a) and forecasts.parquet (step 7c) ...")
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    forecasts = pd.read_parquet(config.FORECASTS_PARQUET)
    err = pd.concat([errors(forecasts, truth, part) for part in forecasts["part"].unique()], ignore_index=True)
    scores, by_h, diagnostics = score_tables(err, truth)
    scores.to_parquet(config.SCORES_PARQUET, index=False)
    by_h.to_parquet(config.SCORES_BY_HORIZON_PARQUET, index=False)
    diagnostics.to_parquet(config.SPLIT_DIAGNOSTICS_PARQUET, index=False)

    for part in scores["part"].unique():
        show = scores[scores["part"] == part].drop(columns=["part", "note"])
        show["coverage %"] = 100 * show.pop("coverage")
        print(f"Scores of {part} (mV; error = forecast - truth; used technique 5 check-ups after each cut-off, "
              f"up to 13,600 h):" + (f"\n  WARNING: {CATALYST_3C_WARNING}" if part == "catalyst_3c" else ""))
        print(show.round(2).to_string(index=False))
        mae = by_h[by_h["part"] == part].pivot_table(index=["cutoff_h", "model"], columns="from_h", values="mae_mV",
                                                    sort=False)
        mae.columns = [f"{int(c):,}-" for c in mae.columns]
        print(f"MAE of {part} (mV) per 1,000 h after the cut-off (column = hours after the cut-off):"
              + (f"\n  WARNING: {CATALYST_3C_WARNING}" if part == "catalyst_3c" else ""))
        print(mae.round(1).to_string())
    if len(diagnostics):
        print("Split forecast of V: DIAGNOSTICS, NOT SCORES (R6 scores it by MAE and end miss only), mV:")
        print(diagnostics.loc[diagnostics["kind"] == "overall", ["cutoff_h", "n", "bias_mV", "rmse_mV"]]
              .round(2).to_string(index=False))
        mae = diagnostics[diagnostics["kind"] == "per_1000_h"].pivot_table(index="cutoff_h", columns="from_h",
                                                                          values="mae_mV", sort=False)
        mae.columns = [f"{int(c):,}-" for c in mae.columns]
        print("Its MAE (mV) per 1,000 h after the cut-off (diagnostic):")
        print(mae.round(1).to_string())
    print(f"Saved: {config.SCORES_PARQUET}, {config.SCORES_BY_HORIZON_PARQUET.name} and "
          f"{config.SPLIT_DIAGNOSTICS_PARQUET.name}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pemwe.score")
    parser.add_argument("--forecasts", action="store_true", help="step 7d: score forecasts.parquet")
    if parser.parse_args(sys.argv[1:] if argv is None else argv).forecasts:
        main_scores()
    else:
        main_truth()


def main_truth() -> None:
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
    print(f"  WARNING (catalyst_3c): {CATALYST_3C_WARNING}")
    print(f"Saved: {config.TRUTH_PARQUET}")


if __name__ == "__main__":
    main()
