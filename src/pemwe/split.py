"""Step 3: split the cell voltage at 3 A/cm² into fixed, resistance, catalyst, and bubbles-and-rest parts.

Run it with:  python -m pemwe.split
It reads data/processed/checkup.parquet (step 2), writes data/processed/split.parquet and prints a short summary.

Method, one row per check-up curve (tech, loop, cyc); each split uses only the readings of its own curve:
- fixed = E_rev = 1.18 V, constant (the temperature effect is handled in step 4).
- At the 10 lowest steps (i_set 0.01 to 0.1 A/cm²): catalyst voltage = V - i x HFR - E_rev, with the measured i.
  A missing HFR at one of these steps is filled with the HFR of the nearest low step of the same curve
  (on a tie, the one at higher current).
- A straight line, catalyst voltage = a + b x log10(i), is fitted to those 10 points; b is the Tafel slope.
- catalyst part = the line at log10(i) of the 3 A/cm² step.
- resistance part = i x HFR at the 3 A/cm² step.
- rest (bubbles and rest) = V - fixed - resistance - catalyst.
- A split is ok only if all 10 low steps are usable (finite V, measured i > 0, finite HFR after filling), the
  3 A/cm² reading has finite V, i > 0 and finite HFR, the 11 readings come from one physical run, and every
  result is finite. Otherwise the reason is stored and the parts are left empty.
- available_at = the latest available_at of all readings of the curve: the split is final only from then on.
  A curve is split only once every physical run it comes from is over (readings' run_over, step 5b).
  Every forecast cut-off is applied to available_at, never to t (t is the time of the 3 A/cm² voltage hold).

Three-cycle catalyst part (Vadi, after step 4d; written to split_3c.parquet, the per-curve split stays):
- For each check-up (tech, loop) whose three curves (cycles 0 to 2) are all split: the low-step catalyst voltage
  and log10(i) are averaged over the three cycles, step by step, and one Tafel line is fitted to the 10 means.
- catalyst_3c = that line at log10(i) of each curve's own 3 A/cm² step; rest_3c = V - 1.18 - resistance -
  catalyst_3c, so catalyst_3c + rest_3c = catalyst + rest for every curve.
- available_at = the latest available_at of the three curves: the values are final only once all three are.
"""
import numpy as np
import pandas as pd

from pemwe import config

CURVE = ["tech", "loop", "cyc"]  # together these name one check-up curve
SPLIT_I_SET = 3.0                # the step whose voltage is split (A/cm²)
N_LOW = 10                       # number of low steps the Tafel line is fitted to


def fill_low_hfr(low: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing HFR at a low step with the HFR of the nearest low step of the same curve.

    Adds HFR_used (the HFR the split uses) and hfr_filled (True where it was filled).
    """
    low = low.sort_values(CURVE + ["step"]).copy()
    low["known_step"] = low["step"].where(low["HFR"].notna())
    g = low.groupby(CURVE)
    prev_step, next_step = g["known_step"].ffill(), g["known_step"].bfill()
    prev_hfr, next_hfr = g["HFR"].ffill(), g["HFR"].bfill()
    use_next = next_step.notna() & (prev_step.isna() | (next_step - low["step"] <= low["step"] - prev_step))
    low["HFR_used"] = low["HFR"].fillna(next_hfr.where(use_next, prev_hfr))
    low["hfr_filled"] = low["HFR"].isna() & low["HFR_used"].notna()
    return low.drop(columns=["known_step"])


def tafel_fit(low: pd.DataFrame, e_rev: str | None = None) -> pd.DataFrame:
    """Straight-line least-squares fit of catalyst voltage (V) against log10(i), per curve.

    Expects only usable low steps (finite V, i > 0, finite HFR_used). Returns a (intercept, V at 1 A/cm²),
    b (slope, V per decade), r2 and n_low (the number of points fitted).
    e_rev: name of a column with E_rev per reading (step 4c); without it, the constant config.E_REV_V.
    """
    d = pd.DataFrame({
        "x": np.log10(low["i"]),
        "y": low["V"] - low["i"] * low["HFR_used"] / 1000 - (low[e_rev] if e_rev else config.E_REV_V),
    })
    g = d.groupby([low[c] for c in CURVE])
    dx = d["x"] - g["x"].transform("mean")
    dy = d["y"] - g["y"].transform("mean")
    sums = pd.DataFrame({"sxy": dx * dy, "sxx": dx * dx, "syy": dy * dy}).groupby([low[c] for c in CURVE]).sum()
    fit = pd.DataFrame({"b": sums["sxy"] / sums["sxx"]})
    fit["a"] = g["y"].mean() - fit["b"] * g["x"].mean()
    fit["r2"] = sums["sxy"] ** 2 / (sums["sxx"] * sums["syy"])
    fit["n_low"] = g.size()
    return fit


def split_curves(readings: pd.DataFrame, e_rev: str | None = None) -> pd.DataFrame:
    """One row per curve: the 3 A/cm² reading, its four voltage parts, the Tafel fit, and why a curve has no split.

    e_rev: name of a column with E_rev per reading (step 4c): the fit uses each low step's own value and the fixed
    part is the value at the 3 A/cm² step. Without it, the constant config.E_REV_V (step 3).
    """
    curves = readings.groupby(CURVE).agg(n_readings=("step", "size"), available_at=("available_at", "max"))
    # step 5b: a curve is final only once every physical run it comes from is over; until then it is left out
    over = readings.groupby(CURVE + ["run"])["run_over"].any().groupby(level=CURVE).all()
    curves = curves[over.reindex(curves.index).fillna(False).astype(bool)]
    top = readings[readings["i_set"] == SPLIT_I_SET].set_index(CURVE)[["t", "T", "i", "V", "HFR"] + ([e_rev] if e_rev else [])]
    low = fill_low_hfr(readings[readings["i_set"] <= config.TAFEL_I_SET_MAX + 1e-9])
    low["has_V"] = np.isfinite(low["V"])
    low["pos_i"] = np.isfinite(low["i"]) & (low["i"] > 0)
    low["has_hfr"] = np.isfinite(low["HFR_used"])
    low["has_erev"] = np.isfinite(low[e_rev]) if e_rev else True  # step 5b: no fit with a missing E_rev
    usable = low["has_V"] & low["pos_i"] & low["has_hfr"] & low["has_erev"]
    checks = low.groupby(CURVE)[["has_V", "pos_i", "has_hfr", "has_erev", "hfr_filled"]].sum()
    checks.columns = ["n_low_V", "n_low_pos_i", "n_low_hfr", "n_low_erev", "n_hfr_filled"]
    fit = tafel_fit(low[usable], e_rev)
    inputs = readings[(readings["i_set"] <= config.TAFEL_I_SET_MAX + 1e-9) | (readings["i_set"] == SPLIT_I_SET)]
    n_runs = inputs.groupby(CURVE)["run"].nunique().rename("n_runs")
    out = curves.join(top).join(checks).join(fit).join(n_runs)
    counts = ["n_low_V", "n_low_pos_i", "n_low_hfr", "n_low_erev", "n_hfr_filled", "n_low", "n_runs"]
    out[counts] = out[counts].fillna(0).astype(int)  # a curve with no low steps at all gets 0, not empty

    # Checks in order of priority: a curve that fails several gets the reason of the first one.
    top_i_ok = np.isfinite(out["i"]) & (out["i"] > 0)
    failed = [
        ("missing 3 A/cm2 hold", ~np.isfinite(out["V"])),
        ("missing 3 A/cm2 HFR", ~np.isfinite(out["HFR"])),
        ("missing low-step hold", out["n_low_V"] < N_LOW),
        ("non-positive current", ~top_i_ok | (out["n_low_pos_i"] < N_LOW)),
        ("missing low-step HFR", out["n_low_hfr"] < N_LOW),
        ("missing E_rev", (out["n_low_erev"] < N_LOW) | ~np.isfinite(out[e_rev] if e_rev else config.E_REV_V)),
        ("mixed runs", out["n_runs"] > 1),
    ]
    out["reason"] = "ok"
    for reason, bad in reversed(failed):
        out.loc[bad, "reason"] = reason

    out["fixed"] = out.pop(e_rev) if e_rev else config.E_REV_V
    out["resistance"] = out["i"] * out["HFR"] / 1000
    out["catalyst"] = out["a"] + out["b"] * np.log10(out["i"].where(top_i_ok))
    out["rest"] = out["V"] - out["fixed"] - out["resistance"] - out["catalyst"]
    out["tafel_mV_dec"] = out["b"] * 1000
    results = ["resistance", "catalyst", "rest", "tafel_mV_dec", "r2"]
    out.loc[(out["reason"] == "ok") & ~np.isfinite(out[results]).all(axis=1), "reason"] = "non-finite result"
    ok = out["reason"] == "ok"
    parts = ["fixed", "resistance", "catalyst", "rest", "tafel_mV_dec", "a", "b", "r2"]
    out.loc[~ok, parts] = np.nan
    return out.drop(columns=["n_low_V", "n_low_pos_i", "n_low_hfr", "n_low_erev"]).reset_index()


CHECKUP = ["tech", "loop"]  # one check-up: three curves (cycles 0 to 2) of one technique in one loop


def three_cycle_split(readings: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """One row per split curve whose check-up has all three cycles split: the three-cycle catalyst part.

    Columns: tech, loop, cyc, available_at (of the check-up), catalyst_3c, rest_3c, tafel_mV_dec_3c, r2_3c.
    """
    ok = splits[splits["reason"] == "ok"]
    n_cyc = ok.groupby(CHECKUP)["cyc"].nunique()
    full = ok[ok.set_index(CHECKUP).index.isin(n_cyc[n_cyc == 3].index)]
    low = fill_low_hfr(readings[readings["i_set"] <= config.TAFEL_I_SET_MAX + 1e-9]).merge(full[CURVE], on=CURVE)
    low["x"] = np.log10(low["i"])
    low["y"] = low["V"] - low["i"] * low["HFR_used"] / 1000 - config.E_REV_V
    m = low.groupby(CHECKUP + ["step"])[["x", "y"]].mean()
    g = m.groupby(CHECKUP)
    dx, dy = m["x"] - g["x"].transform("mean"), m["y"] - g["y"].transform("mean")
    sums = pd.DataFrame({"sxy": dx * dy, "sxx": dx * dx, "syy": dy * dy}).groupby(CHECKUP).sum()
    fit = pd.DataFrame({"b3": sums["sxy"] / sums["sxx"]})
    fit["a3"] = g["y"].mean() - fit["b3"] * g["x"].mean()
    fit["r2_3c"] = sums["sxy"] ** 2 / (sums["sxx"] * sums["syy"])
    out = full[CURVE + ["i", "V", "resistance"]].join(fit, on=CHECKUP)
    out.insert(3, "available_at", full.groupby(CHECKUP)["available_at"].transform("max"))
    out["catalyst_3c"] = out["a3"] + out["b3"] * np.log10(out["i"])
    out["rest_3c"] = out["V"] - config.E_REV_V - out["resistance"] - out["catalyst_3c"]
    out["tafel_mV_dec_3c"] = out["b3"] * 1000
    return out.drop(columns=["i", "V", "resistance", "a3", "b3"]).reset_index(drop=True)


def main() -> None:
    print(f"Reading {config.CHECKUP_PARQUET.name} ...")
    readings = pd.read_parquet(config.CHECKUP_PARQUET)
    out = split_curves(readings)
    out.to_parquet(config.SPLIT_PARQUET, index=False)
    s3 = three_cycle_split(readings, out)
    s3.to_parquet(config.SPLIT_3C_PARQUET, index=False)

    ok = out["reason"] == "ok"
    clean = out["t"] < config.T_CLEAN_MAX_H  # by t: historical count only (cut-offs use available_at)
    print(f"Curves: {len(out):,}; split: {int(ok.sum()):,} ({int((ok & clean).sum()):,} with t before "
          f"{config.T_CLEAN_MAX_H:,} h; by t, historical)")
    print("No split:", out.loc[~ok, "reason"].value_counts().to_dict())
    print(f"Curves with a filled low-step HFR: {int((out['n_hfr_filled'] > 0).sum())}")
    ref = out[(out["tech"] == 3) & (out["cyc"] == 2) & out["loop"].isin([1, 260])]
    cols = ["loop", "t", "T", "V", "fixed", "resistance", "catalyst", "rest", "tafel_mV_dec", "r2"]
    print("Technique 3, cycle 2, 3 A/cm2:")
    print(ref[cols].round(4).to_string(index=False))
    print(f"Three-cycle catalyst part: {len(s3):,} curves in {s3.groupby(CHECKUP).ngroups:,} check-ups with all three cycles split")
    print(f"Saved: {config.SPLIT_PARQUET} and {config.SPLIT_3C_PARQUET.name}")


if __name__ == "__main__":
    main()
