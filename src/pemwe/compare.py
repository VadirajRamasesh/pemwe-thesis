"""Step 8c: the main comparison (TEST_RULES.md, R6) and which part carries the miss of V.

Run it with:  python -m pemwe.compare   (after python -m pemwe.score --forecasts)
It reads scores.parquet and split_diagnostics.parquet (step 7d; the split forecast's bias is a diagnostic, R6),
and forecasts.parquet and truth.parquet to recompute the error at each check-up with the scorer's own function
(score.errors), and writes, in mV:
- comparison.parquet: for every cut-off and each of the four models fitted to V (R4), the model's MAE and end miss
  next to those of the split forecast (step 8b), and the differences split - model: in MAE, and in the size of the
  end miss (|end miss|). Negative = the split forecast misses less. Both are scored on the same check-ups: the same
  number and the same check-ups, all and in the end window (checked; Codex review of steps 5b to 8, fix 4).
- miss_by_part.parquet: for every cut-off and each forecast of V (the four models and the split forecast), V's
  bias and end miss next to those of resistance and catalyst + rest under the models that make it: the same model
  for the four, the later-half line and the ln(t) curve for the split forecast. V = 1.18 V + resistance +
  catalyst + rest on the same check-ups (checked as above), so the parts' misses add up to V's (checked). Given in
  mV, not as shares,
  because the two parts can miss in opposite directions.
Development evidence (R1): the split pairing was chosen knowing this dataset's shapes; the second dataset tests it
blind.
"""
import numpy as np
import pandas as pd

from pemwe import config, forecast, score

SPLIT_MODEL = "split"
SUM_TOL_MV = 1e-6  # the parts' misses must add up to V's within this
COMPARED_PARTS = ["V", "resistance", "catalyst_rest"]


def checkups(err: pd.DataFrame, scores: pd.DataFrame, cutoff_h, part: str, model: str) -> tuple[set, set]:
    """The check-ups (technique, loop) a forecast was scored on, all and in the end window (R6), from the errors at
    each check-up (score.errors). Their number must be the n and n_end in the scores, so the errors belong to them."""
    g = err[(err["cutoff_h"] == cutoff_h) & (err["part"] == part) & (err["model"] == model)]
    end = g[(g["t"] >= score.END_FROM_H) & (g["t"] < config.T_CLEAN_MAX_H)]
    row = scores[(scores["cutoff_h"] == cutoff_h) & (scores["part"] == part) & (scores["model"] == model)]
    if len(row) != 1 or (len(g), len(end)) != (row["n"].iloc[0], row["n_end"].iloc[0]):
        raise ValueError(f"the errors at each check-up do not match the scores ({part}, {model}, {cutoff_h} h)")
    return set(zip(g["tech"], g["loop"])), set(zip(end["tech"], end["loop"]))


def comparison_table(scores: pd.DataFrame, err: pd.DataFrame) -> pd.DataFrame:
    """R6 main comparison: the split forecast's MAE and end miss next to each of the four models fitted to V.
    NaN where the split forecast has no forecast at that cut-off (Vadi, step 8 Q1). err: the errors at each
    check-up (score.errors), to check that both are scored on the same check-ups."""
    v = scores[scores["part"] == "V"]
    split = v.loc[v["model"] == SPLIT_MODEL, ["cutoff_h", "n", "n_end", "mae_mV", "end_miss_mV"]]
    split = split.rename(columns={"n": "split_n", "n_end": "split_n_end", "mae_mV": "split_mae_mV",
                                  "end_miss_mV": "split_end_miss_mV"})
    d = v.loc[v["model"].isin(list(forecast.MODELS)), ["cutoff_h", "model", "n", "n_end", "mae_mV", "end_miss_mV"]]
    d = d.merge(split, on="cutoff_h", how="left", validate="many_to_one")
    has = d["split_n"].notna()
    if ((d.loc[has, "split_n"] != d.loc[has, "n"]) | (d.loc[has, "split_n_end"] != d.loc[has, "n_end"])).any():
        raise ValueError("the split forecast and a model are not scored on the same check-ups")
    for r in d[has].itertuples():
        if checkups(err, scores, r.cutoff_h, "V", r.model) != checkups(err, scores, r.cutoff_h, "V", SPLIT_MODEL):
            raise ValueError("the split forecast and a model are not scored on the same check-ups")
    d["mae_split_minus_model_mV"] = d["split_mae_mV"] - d["mae_mV"]
    d["abs_end_split_minus_model_mV"] = d["split_end_miss_mV"].abs() - d["end_miss_mV"].abs()
    return d.drop(columns=["split_n", "split_n_end"]).reset_index(drop=True)


def miss_by_part(scores: pd.DataFrame, err: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """R6 which part carries the miss: V's bias and end miss and those of the two parts that make each forecast.
    err: the errors at each check-up (score.errors), to check that V and the parts are scored on the same
    check-ups. diagnostics: the split forecast's bias (a diagnostic, not a score; R6), from score.score_tables."""
    makers = {model: {"resistance": model, "catalyst_rest": model} for model in forecast.MODELS}
    makers[SPLIT_MODEL] = forecast.SPLIT
    s = scores.set_index(["cutoff_h", "part", "model"]).copy()
    d = diagnostics[diagnostics["kind"] == "overall"].set_index(["cutoff_h", "part", "model"])
    split_rows = s.index[s.index.get_level_values("model") == SPLIT_MODEL]
    if not (split_rows.isin(d.index).all() and d.index.isin(s.index).all()):
        raise ValueError("the split forecast's diagnostics do not match its scores")
    s.loc[d.index, "bias_mV"] = d["bias_mV"]
    rows = []
    for cutoff_h in sorted(scores["cutoff_h"].unique()):
        for v_model, parts in makers.items():
            if (cutoff_h, "V", v_model) not in s.index:
                continue  # no forecast of V by this model at this cut-off
            row = {"cutoff_h": cutoff_h, "model": v_model,
                   "resistance_model": parts["resistance"], "catalyst_rest_model": parts["catalyst_rest"]}
            v_checkups = checkups(err, scores, cutoff_h, "V", v_model)
            for part, model in parts.items():
                if checkups(err, scores, cutoff_h, part, model) != v_checkups:
                    raise ValueError(f"{part} ({model}) and V ({v_model}) are not scored on the same check-ups")
            for col, name in [("bias_mV", "bias"), ("end_miss_mV", "end_miss")]:
                row[f"{name}_V_mV"] = s.loc[(cutoff_h, "V", v_model), col]
                for part, model in parts.items():
                    if s.loc[(cutoff_h, part, model), "n"] != s.loc[(cutoff_h, "V", v_model), "n"]:
                        raise ValueError(f"{part} ({model}) and V ({v_model}) are not scored on the same check-ups")
                    row[f"{name}_{part}_mV"] = s.loc[(cutoff_h, part, model), col]
                added = row[f"{name}_resistance_mV"] + row[f"{name}_catalyst_rest_mV"]
                if not np.isclose(row[f"{name}_V_mV"], added, rtol=0, atol=SUM_TOL_MV):
                    raise ValueError(f"the parts' {name} does not add up to V's ({v_model}, {cutoff_h} h)")
            rows.append(row)
    return pd.DataFrame(rows)


def errors_at_checkups(forecasts: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """The error of every forecast of V and the two parts at each check-up, by the scorer's own function."""
    return pd.concat([score.errors(forecasts, truth, p) for p in COMPARED_PARTS], ignore_index=True)


def main() -> None:
    print("Reading scores.parquet and split_diagnostics.parquet (step 7d), and forecasts.parquet and truth.parquet"
          " (errors at each check-up) ...")
    scores = pd.read_parquet(config.SCORES_PARQUET)
    diagnostics = pd.read_parquet(config.SPLIT_DIAGNOSTICS_PARQUET)
    err = errors_at_checkups(pd.read_parquet(config.FORECASTS_PARQUET), pd.read_parquet(config.TRUTH_PARQUET))
    comp = comparison_table(scores, err)
    miss = miss_by_part(scores, err, diagnostics)
    comp.to_parquet(config.COMPARISON_PARQUET, index=False)
    miss.to_parquet(config.MISS_BY_PART_PARQUET, index=False)

    print("Main comparison (R6), V in mV: each model fitted to V against the split forecast (resistance later half"
          " + catalyst_rest ln t).\n  Differences are split - model; negative = the split forecast misses less."
          " Development evidence (R1).")
    print(comp.round(2).to_string(index=False))
    print("Which part carries the miss (R6), mV: V's bias and end miss = resistance's + catalyst_rest's"
          " (under the models that make that forecast).")
    print(miss.round(2).to_string(index=False))
    print(f"Saved: {config.COMPARISON_PARQUET} and {config.MISS_BY_PART_PARQUET.name}")


if __name__ == "__main__":
    main()
