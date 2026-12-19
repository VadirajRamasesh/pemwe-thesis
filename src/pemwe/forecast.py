"""Steps 7b and 7c: the four forecast models, their 90 % band (TEST_RULES.md, R4 and R5), and the forecasts.

Run it with:  python -m pemwe.forecast
It reads forecast_input.parquet (step 5) and truth.parquet (step 7a), and writes, for the total voltage V and the
parts (step 8a: resistance, catalyst_rest and catalyst_3c; TEST_RULES.md, R3):
- forecast_fits.parquet: the fit of each model at each forecast cut-off (a, b, their clustered covariance, s and
  the counts);
- forecasts.parquet: each model's forecast, se(t) and 90 % band (low, high) at every truth check-up not used in
  the fit (available_at_first at or after the cut-off; Vadi, step 7 Q4), at the check-up's mean t (Q3). The truth
  table gives only the times; its values are not read here (scoring is step 7d).
- In both, note = the noise warning (R3) on the catalyst_3c rows, empty on the others.

- Fit rows (R2): the forecast_input rows of that cut-off only, without the curves flagged event_overlap or
  first_after_event as known at the cut-off; low R² stays.
- The four models (R4; Vadi, D2), each part = a + b·x:
  straight    x = t, all fit rows (the main model)
  flat        b = 0: the mean of the fit rows with t in the last 500 h before the cut-off (the reference)
  log         x = ln(t), all fit rows (levelling off)
  later_half  x = t, only the fit rows with t at or after half the cut-off (skips the early HFR fall)
- Least squares, every curve weighted equally; covariance of (a, b) clustered by loop, with the same correction as
  step 4c (number of loops / (number of loops - 1)).
- A model is fitted only if its rows cover at least 5 loops; otherwise it gives no forecast (Vadi, step 7 Q1).
- s (R5; Vadi, step 7 Q2): the residuals are averaged per check-up (technique and loop), and
  s = sqrt(sum of their squares / (n - p)), n = number of check-ups in the model's rows, p = number of fitted
  parameters (2, or 1 for the flat line), so the band is not too narrow.
- Band (R5): forecast ± 1.645 × sqrt(se(t)² + s²), se(t) = the clustered standard error of the fitted model at t.
- Split forecast (step 8b; R6 as changed under R13): V = 1.18 V + the later-half line of resistance + the ln(t)
  curve of catalyst_rest, at every truth check-up; saved in forecasts.parquet as part "V", model "split". It has no
  band (R6 scores it by MAE and end miss only), and no forecast where either of its two models has none (fewer than
  5 loops; Vadi, step 8 Q1).
"""
import numpy as np
import pandas as pd

from pemwe import config, score

MODELS = {"straight": 2, "flat": 1, "log": 2, "later_half": 2}  # model -> p, the number of fitted parameters
MIN_LOOPS = 5
FLAT_WINDOW_H = 500.0
BAND_Z = 1.645  # R5: 90 % band
CHECKUP = ["tech", "loop"]
SPLIT = {"resistance": "later_half", "catalyst_rest": "log"}  # R6 split forecast: part -> its model (Vadi, 18 Dec)
FIT_FIELDS = ["a", "b", "var_a", "cov_ab", "var_b", "s", "n_rows", "n_checkups", "n_loops", "t_first", "t_last"]


def fit_rows(forecast_input: pd.DataFrame, cutoff_h: float, part: str) -> pd.DataFrame:
    """The rows a forecast at this cut-off may use (R2): that cut-off's block, no event flag as known then, a value.
    It checks the block itself, whatever its label says (Codex review of steps 5b to 8, fix 1): an error if a row
    became final at or after the cut-off (available_at), or, for catalyst_3c, if a row with a value has its
    three-cycle values final at or after the cut-off or not dated (available_at_3c). Such a row means step 5 is
    broken; dropping it would hide that."""
    d = forecast_input[forecast_input["cutoff_h"] == cutoff_h]
    late = ~(d["available_at"] < cutoff_h)  # also catches a missing available_at
    if late.any():
        raise ValueError(f"{int(late.sum())} rows of the {cutoff_h} h block became final at or after the cut-off")
    if part == "catalyst_3c":
        late_3c = np.isfinite(d[part]) & ~(d["available_at_3c"] < cutoff_h)
        if late_3c.any():
            raise ValueError(f"{int(late_3c.sum())} catalyst_3c values of the {cutoff_h} h block became final at or "
                             "after the cut-off, or have no available_at_3c")
    d = d[~d["event_overlap"] & ~d["first_after_event"]]
    return d[np.isfinite(d[part])]


def model_rows(rows: pd.DataFrame, model: str, cutoff_h: float) -> pd.DataFrame:
    """The fit rows that a model uses: all, the last 500 h (flat) or t at or after half the cut-off (later_half)."""
    if model == "flat":
        return rows[rows["t"] >= cutoff_h - FLAT_WINDOW_H]
    if model == "later_half":
        return rows[rows["t"] >= cutoff_h / 2]
    return rows


def x_of(t, model: str) -> np.ndarray:
    """The x of part = a + b·x: t, ln(t), or nothing (flat: only a)."""
    t = np.asarray(t, dtype=float)
    if model == "log":
        if (t <= 0).any():
            raise ValueError("ln(t) needs t > 0")
        return np.log(t)
    return t


def clustered_ls(X: np.ndarray, y: np.ndarray, cluster) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares y = X beta; the covariance of beta clustered by `cluster` (G / (G - 1) correction, as in
    step 4c). Returns beta, its covariance and the residuals."""
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    e = y - X @ beta
    _, cl = np.unique(np.asarray(cluster), return_inverse=True)
    g = int(cl.max()) + 1
    score = np.zeros((g, X.shape[1]))
    np.add.at(score, cl, X * e[:, None])  # per cluster: sum of x times residual
    cov = g / (g - 1) * xtx_inv @ (score.T @ score) @ xtx_inv
    return beta, cov, e


def fit_model(rows: pd.DataFrame, part: str, model: str, cutoff_h: float) -> dict:
    """Fit one model to one part on the fit rows of one cut-off. All values NaN if fewer than 5 loops."""
    d = model_rows(rows, model, cutoff_h)
    p = MODELS[model]
    out = {"model": model, "part": part, "cutoff_h": cutoff_h, "p": p, "n_rows": len(d),
           "n_checkups": d.groupby(CHECKUP).ngroups if len(d) else 0, "n_loops": d["loop"].nunique(),
           "t_first": d["t"].min() if len(d) else np.nan, "t_last": d["t"].max() if len(d) else np.nan}
    if out["n_loops"] < MIN_LOOPS:
        return out | {k: np.nan for k in ["a", "b", "var_a", "cov_ab", "var_b", "s"]}
    y = d[part].to_numpy(dtype=float)
    X = np.ones((len(d), 1)) if model == "flat" else np.column_stack([np.ones(len(d)), x_of(d["t"], model)])
    beta, cov, e = clustered_ls(X, y, d["loop"])
    r = pd.Series(e, index=d.index).groupby([d["tech"], d["loop"]]).mean()  # residual per check-up
    s = float(np.sqrt(np.sum(r.to_numpy() ** 2) / (len(r) - p)))
    if model == "flat":
        return out | {"a": beta[0], "b": 0.0, "var_a": cov[0, 0], "cov_ab": 0.0, "var_b": 0.0, "s": s}
    return out | {"a": beta[0], "b": beta[1], "var_a": cov[0, 0], "cov_ab": cov[0, 1], "var_b": cov[1, 1], "s": s}


def predict(fit: dict, t) -> pd.DataFrame:
    """The forecast of a fitted model at times t, with se(t) and the 90 % band (R5)."""
    t = np.asarray(t, dtype=float)
    x = np.zeros_like(t) if fit["model"] == "flat" else x_of(t, fit["model"])
    forecast = fit["a"] + fit["b"] * x
    se = np.sqrt(fit["var_a"] + 2 * x * fit["cov_ab"] + x * x * fit["var_b"])
    half = BAND_Z * np.sqrt(se ** 2 + fit["s"] ** 2)
    return pd.DataFrame({"t": t, "forecast": forecast, "se": se, "low": forecast - half, "high": forecast + half})


def fits_table(forecast_input: pd.DataFrame, parts, cutoffs) -> pd.DataFrame:
    """Every model fitted to every part at every cut-off."""
    rows = []
    for cutoff_h in cutoffs:
        for part in parts:
            r = fit_rows(forecast_input, cutoff_h, part)
            rows += [fit_model(r, part, model, cutoff_h) for model in MODELS]
    return pd.DataFrame(rows)


def forecasts_table(forecast_input: pd.DataFrame, truth: pd.DataFrame, parts, cutoffs):
    """The fits, and every fit's forecast and band at the truth check-ups not used in it (step 7c)."""
    fits = fits_table(forecast_input, parts, cutoffs)
    out = []
    for fit in fits.to_dict("records"):
        later = truth[truth["available_at_first"] >= fit["cutoff_h"]]
        keys = pd.DataFrame({"cutoff_h": fit["cutoff_h"], "part": fit["part"], "model": fit["model"],
                             "tech": later["tech"].to_numpy(), "loop": later["loop"].to_numpy()})
        out.append(pd.concat([keys, predict(fit, later["t"])], axis=1))
    return fits, pd.concat(out, ignore_index=True)


def split_forecast(forecasts: pd.DataFrame) -> pd.DataFrame:
    """R6 split forecast (step 8b): V = 1.18 V + resistance (later-half line) + catalyst_rest (ln(t) curve) at every
    check-up both are forecast at; no band. NaN where either model has no forecast (fewer than 5 loops)."""
    keys = ["cutoff_h", "tech", "loop"]
    pieces = []
    for part, model in SPLIT.items():
        p = forecasts[(forecasts["part"] == part) & (forecasts["model"] == model)]
        if p.empty:
            raise ValueError(f"no {model} forecasts of {part}")
        pieces.append(p[keys + ["t", "forecast"]].rename(columns={"t": f"t_{part}", "forecast": part}))
    d = pieces[0].merge(pieces[1], on=keys, how="outer", validate="one_to_one", indicator=True)
    if (d["_merge"] != "both").any():
        raise ValueError("the two parts are not forecast at the same check-ups")
    if not np.allclose(d["t_resistance"], d["t_catalyst_rest"]):
        raise ValueError("the two parts are not forecast at the same time")
    return pd.DataFrame({"cutoff_h": d["cutoff_h"], "part": "V", "model": "split", "tech": d["tech"],
                         "loop": d["loop"], "t": d["t_resistance"],
                         "forecast": config.E_REV_V + d["resistance"] + d["catalyst_rest"],
                         "se": np.nan, "low": np.nan, "high": np.nan})


def main() -> None:
    print("Reading forecast_input.parquet (step 5) and the truth check-up times (step 7a) ...")
    forecast_input = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    truth = pd.read_parquet(config.TRUTH_PARQUET, columns=["tech", "loop", "t", "available_at_first"])
    fits, forecasts = forecasts_table(forecast_input, truth, score.PARTS, config.CUTOFFS_H)
    forecasts = pd.concat([forecasts, split_forecast(forecasts)], ignore_index=True)  # step 8b
    fits["note"], forecasts["note"] = score.catalyst_3c_note(fits["part"]), score.catalyst_3c_note(forecasts["part"])
    fits.to_parquet(config.FORECAST_FITS_PARQUET, index=False)
    forecasts.to_parquet(config.FORECASTS_PARQUET, index=False)
    for part in score.PARTS:
        f = fits[fits["part"] == part]
        show = f[["cutoff_h", "model", "n_loops", "n_checkups", "t_first"]].copy()
        show["a (V)"] = f["a"]
        show["b (mV per 1,000 h, or per unit of ln t)"] = 1e6 * f["b"].where(f["model"] != "log", f["b"] / 1000)
        show["s (mV)"] = 1000 * f["s"]
        print(f"Fits of {part}:" + (f" ({score.CATALYST_3C_WARNING})" if part == "catalyst_3c" else ""))
        print(show.round(4).to_string(index=False))
    v = forecasts[forecasts["part"] == "V"]
    last = v.loc[v.groupby(["cutoff_h", "model"])["t"].idxmax()]
    last = last.assign(half_band_mV=1000 * (last["high"] - last["forecast"]))
    print("Forecast of V at the last truth check-up (no truth values here; scores are step 7d):")
    print(last[["cutoff_h", "model", "loop", "t", "forecast", "low", "high", "half_band_mV"]].round(4).to_string(index=False))
    print("Forecast rows per cut-off (all parts):", forecasts.groupby("cutoff_h").size().to_dict())
    print(f"Saved: {config.FORECAST_FITS_PARQUET} and {config.FORECASTS_PARQUET.name}")


if __name__ == "__main__":
    main()
