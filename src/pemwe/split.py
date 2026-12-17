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
- No split if the 11 readings used (10 low steps and 3 A/cm²) come from more than one physical run ("mixed runs").
- available_at = the latest available_at of all readings of the curve: the split is final only from then on.
  Every forecast cut-off is applied to available_at, never to t (t is the time of the 3 A/cm² voltage hold).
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


def tafel_fit(low: pd.DataFrame) -> pd.DataFrame:
    """Straight-line least-squares fit of catalyst voltage (V) against log10(i), per curve.

    Returns a (intercept, V at 1 A/cm²), b (slope, V per decade), r2 and the counts n_low and n_hfr_filled.
    """
    d = pd.DataFrame({
        "x": np.log10(low["i"]),
        "y": low["V"] - low["i"] * low["HFR_used"] / 1000 - config.E_REV_V,
    })
    g = d.groupby([low[c] for c in CURVE])
    dx = d["x"] - g["x"].transform("mean")
    dy = d["y"] - g["y"].transform("mean")
    sums = pd.DataFrame({"sxy": dx * dy, "sxx": dx * dx, "syy": dy * dy}).groupby([low[c] for c in CURVE]).sum()
    fit = pd.DataFrame({"b": sums["sxy"] / sums["sxx"]})
    fit["a"] = g["y"].mean() - fit["b"] * g["x"].mean()
    fit["r2"] = sums["sxy"] ** 2 / (sums["sxx"] * sums["syy"])
    fit["n_low"] = g.size()
    fit["n_hfr_filled"] = low.groupby(CURVE)["hfr_filled"].sum()
    fit["n_low_hfr_used"] = low.groupby(CURVE)["HFR_used"].count()
    return fit


def split_curves(readings: pd.DataFrame) -> pd.DataFrame:
    """One row per curve: the 3 A/cm² reading, its four voltage parts, the Tafel fit, and why a curve has no split."""
    curves = readings.groupby(CURVE).agg(n_readings=("step", "size"), available_at=("available_at", "max"))
    top = readings[readings["i_set"] == SPLIT_I_SET].set_index(CURVE)[["t", "T", "i", "V", "HFR"]]
    low = fill_low_hfr(readings[readings["i_set"] <= config.TAFEL_I_SET_MAX + 1e-9])
    fit = tafel_fit(low)
    inputs = readings[(readings["i_set"] <= config.TAFEL_I_SET_MAX + 1e-9) | (readings["i_set"] == SPLIT_I_SET)]
    n_runs = inputs.groupby(CURVE)["run"].nunique().rename("n_runs")
    out = curves.join(top).join(fit).join(n_runs)
    counts = ["n_low", "n_hfr_filled", "n_low_hfr_used", "n_runs"]
    out[counts] = out[counts].fillna(0).astype(int)  # a curve with no low steps at all gets 0, not empty

    out["reason"] = "ok"
    out.loc[out["n_runs"] > 1, "reason"] = "mixed runs"
    out.loc[out["n_low_hfr_used"] < N_LOW, "reason"] = "missing low-step HFR"
    out.loc[out["n_low"] < N_LOW, "reason"] = "missing low-step hold"
    out.loc[out["HFR"].isna(), "reason"] = "missing 3 A/cm2 HFR"
    out.loc[out["V"].isna(), "reason"] = "missing 3 A/cm2 hold"
    ok = out["reason"] == "ok"

    out["fixed"] = config.E_REV_V
    out["resistance"] = out["i"] * out["HFR"] / 1000
    out["catalyst"] = out["a"] + out["b"] * np.log10(out["i"])
    out["rest"] = out["V"] - out["fixed"] - out["resistance"] - out["catalyst"]
    out["tafel_mV_dec"] = out["b"] * 1000
    parts = ["fixed", "resistance", "catalyst", "rest", "tafel_mV_dec", "a", "b", "r2"]
    out.loc[~ok, parts] = np.nan
    return out.drop(columns=["n_low_hfr_used"]).reset_index()


def main() -> None:
    print(f"Reading {config.CHECKUP_PARQUET.name} ...")
    out = split_curves(pd.read_parquet(config.CHECKUP_PARQUET))
    out.to_parquet(config.SPLIT_PARQUET, index=False)

    ok = out["reason"] == "ok"
    clean = out["t"] < config.T_CLEAN_MAX_H
    print(f"Curves: {len(out):,}; split: {int(ok.sum()):,} ({int((ok & clean).sum()):,} before {config.T_CLEAN_MAX_H:,} h)")
    print("No split:", out.loc[~ok, "reason"].value_counts().to_dict())
    print(f"Curves with a filled low-step HFR: {int((out['n_hfr_filled'] > 0).sum())}")
    ref = out[(out["tech"] == 3) & (out["cyc"] == 2) & out["loop"].isin([1, 260])]
    cols = ["loop", "t", "T", "V", "fixed", "resistance", "catalyst", "rest", "tafel_mV_dec", "r2"]
    print("Technique 3, cycle 2, 3 A/cm2:")
    print(ref[cols].round(4).to_string(index=False))
    print(f"Saved: {config.SPLIT_PARQUET}")


if __name__ == "__main__":
    main()
