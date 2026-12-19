"""Step 4c: the temperature effect.

Run it with:  python -m pemwe.temperature
It reads data/processed/checkup.parquet (step 2) and curves.parquet (steps 4a and 4b), and writes:
- curves_t.parquet: curves.parquet plus T_used and the split with E_rev per reading (fixed_T, catalyst_T, rest_T,
  tafel_mV_dec_T, r2_T). The constant-1.18 V columns (fixed, catalyst, rest, tafel_mV_dec, r2) stay, so the
  thesis can show both versions and the size of the difference. The constant-1.18 V version is the main one; the
  E_rev-per-reading version is an upper bound of the temperature effect (Vadi, after step 4c: the block
  temperature is a weak stand-in for the cell's own temperature).
- t_slopes.parquet: for each cut-off, the measured slope of each part against temperature, and whether a
  correction to 80 °C is used.
- curves_80.parquet: for each cut-off, the split curves available before it, with their parts corrected to 80 °C
  using that cut-off's slopes only. A forecast at a cut-off must use only the rows of that cut-off.

Method:
- E_rev(T) = 1.18 V - 0.85 mV/K x (T - 80 °C), per reading, with each step's own temperature.
- T_used = T as measured, except inside the cold spells (sensor error, step 4b): there, the median T of the same
  check-up step (tech, cyc, step) in the last 5 reliable loops before the spell started (earlier data only).
- Slopes: differences between consecutive loops of the same curve type (tech, cyc), all six types together:
  d(part) = c + s x d(T_used), least squares, with T_used at the 3 A/cm² step; c takes up the slow ageing between
  two loops. Only pairs where both curves are split, have a reliable temperature, carry no event flag and are
  available before the cut-off. The standard error is clustered by loop (the curves of one loop share its
  temperature, so they are not independent).
- A part is corrected, part_80 = part - s x (T_used - 80), only if |s| > 2 standard errors and the correction
  predicts left-out loops better than no correction (leave one loop out; on the fitting data itself a fitted
  slope always lowers the scatter, so that test would say nothing). Otherwise part_80 = part.
- fixed_80 = 1.18 V in both versions (E_rev at 80 °C).
  V_80 = fixed_80 + resistance_80 + catalyst_80 + rest_80 (constant E_rev);
  V_T_80 = fixed_80 + resistance_80 + catalyst_T_80 + rest_T_80 (E_rev per reading).
"""
import numpy as np
import pandas as pd

from pemwe import config, flags, split

CURVE = split.CURVE                      # tech, loop, cyc: one check-up curve
STEP = ["tech", "cyc", "step"]           # one check-up step of one curve type, in any loop
PARTS = ["V", "HFR", "resistance", "catalyst", "rest", "catalyst_T", "rest_T"]  # slopes are measured for these
CORRECTABLE = ["resistance", "catalyst", "rest", "catalyst_T", "rest_T"]          # these may be corrected to 80 °C
MIN_T_RATIO = 2.0                        # a slope is clear if it is more than this many standard errors from zero
EVENT_FLAGS = ["event_overlap", "first_after_event"]
BLOCK_LOOPS = 1  # step 5b: blocked validation leaves out each loop and its neighbours
T_SPLIT_COLS = {"reason": "reason_T", "fixed": "fixed_T", "catalyst": "catalyst_T", "rest": "rest_T",
                "tafel_mV_dec": "tafel_mV_dec_T", "r2": "r2_T"}


def e_rev(T):
    """Reversible voltage (V) at temperature T (°C)."""
    return config.E_REV_V + config.E_REV_DVDT_V_PER_K * (T - config.E_REV_T_REF_C)


def temperature_used(readings: pd.DataFrame) -> pd.DataFrame:
    """Add T_substituted (the reading lies in a cold spell) and T_used (the temperature the split uses)."""
    out = readings.copy()
    spell = flags.in_cold_spell(out["t"])
    out["T_substituted"] = spell
    out["T_used"] = out["T"].astype(float)
    for start, end in config.COLD_SPELLS_H:
        inside = (out["t"] >= start) & (out["t"] <= end)
        if not inside.any():
            continue
        before = out[~spell & (out["available_at"] < start)].sort_values("t")
        last = before.groupby(STEP).tail(config.T_SUB_LOOPS)
        median = last.groupby(STEP)["T"].median().rename("T_sub")
        out.loc[inside, "T_used"] = out.loc[inside, STEP].join(median, on=STEP)["T_sub"].to_numpy(dtype=float)
    return out


def split_t(readings: pd.DataFrame) -> pd.DataFrame:
    """The split with E_rev per reading: one row per curve with T_used (3 A/cm² step) and the *_T columns."""
    r = temperature_used(readings)
    r["E_rev_T"] = e_rev(r["T_used"])
    s = split.split_curves(r, e_rev="E_rev_T").set_index(CURVE)
    out = s[list(T_SPLIT_COLS)].rename(columns=T_SPLIT_COLS)
    out.insert(0, "T_used", r[r["i_set"] == split.SPLIT_I_SET].set_index(CURVE)["T_used"])
    return out.reset_index()


def add_split_t(curves: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """The curve table plus T_used and the *_T columns."""
    return curves.merge(split_t(readings), on=CURVE, how="left", validate="one_to_one")


def loop_pairs(curves: pd.DataFrame, cutoff_h: float, flags_at: pd.DataFrame | None = None) -> pd.DataFrame:
    """Differences (loop k+1 minus loop k) of T_used and PARTS between consecutive loops of the same curve type.

    Only curves that are split, have a reliable temperature, carry no event flag and are available before the
    cut-off. The column loop holds the later loop of each pair.
    flags_at (step 5b): the event flags as known at each cut-off (flags.flags_at); without it, the curves' own.
    """
    if flags_at is not None:
        snap = flags_at[flags_at["cutoff_h"] == cutoff_h].set_index(CURVE)[EVENT_FLAGS]
        curves = curves.drop(columns=EVENT_FLAGS).join(snap, on=CURVE)
        curves[EVENT_FLAGS] = curves[EVENT_FLAGS].eq(True)  # curves after the cut-off have none; they are left out
    use = ((curves["reason"] == "ok") & (curves["reason_T"] == "ok") & ~curves["T_unreliable"] & ~curves["event_overlap"]
           & ~curves["first_after_event"] & (curves["available_at"] < cutoff_h))
    cols = ["T_used"] + PARTS
    later = curves.loc[use, CURVE + cols]
    earlier = later.assign(loop=later["loop"] + 1)  # loop k, relabelled k+1 so it lines up with its successor
    m = later.merge(earlier, on=CURVE, suffixes=("", "_prev"))
    d = pd.DataFrame({col: m[col] - m[col + "_prev"] for col in cols})
    return pd.concat([m[CURVE], d], axis=1)


def fit_slope(x, y, cluster, block: int = 0) -> dict:
    """Least squares y = c + s x, with the standard error of s clustered by `cluster`.

    Also the root-mean-square error on left-out clusters (each cluster predicted by a fit without it), with the
    slope (c + s x) and without it (c only). block (step 5b): also leave out the clusters within this distance
    (cluster = loop number), because the pair of loop k and the pairs of loops k - 1 and k + 1 share a curve.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    _, cl = np.unique(np.asarray(cluster), return_inverse=True)
    n, n_cl = len(x), int(cl.max()) + 1 if len(x) else 0
    if n_cl < 3:
        return {"slope": np.nan, "se": np.nan, "n_pairs": n, "n_loops": n_cl,
                "loo_rms_without": np.nan, "loo_rms_with": np.nan}
    xm = x - x.mean()
    sxx = np.sum(xm * xm)
    s = np.sum(xm * y) / sxx
    c = y.mean() - s * x.mean()
    score = np.bincount(cl, weights=xm * (y - c - s * x), minlength=n_cl)  # per-cluster sum of x times residual
    se = np.sqrt(n_cl / (n_cl - 1) * np.sum(score ** 2)) / sxx

    u = np.unique(np.asarray(cluster, dtype=float))  # the cluster values, sorted (cl indexes them)
    lo, hi = np.searchsorted(u, u - block, side="left"), np.searchsorted(u, u + block, side="right")

    def without(w):  # sum over all pairs except those of each cluster and its neighbours, one value per cluster
        cum = np.r_[0.0, np.cumsum(np.bincount(cl, weights=w, minlength=n_cl))]
        return w.sum() - (cum[hi] - cum[lo])

    k, sx, sy, sxx_k, sxy_k = without(np.ones(n)), without(x), without(y), without(x * x), without(x * y)
    s_k = (sxy_k - sx * sy / k) / (sxx_k - sx * sx / k)
    c_k = (sy - s_k * sx) / k
    rms_with = np.sqrt(np.mean((y - c_k[cl] - s_k[cl] * x) ** 2))
    rms_without = np.sqrt(np.mean((y - (sy / k)[cl]) ** 2))
    return {"slope": s, "se": se, "n_pairs": n, "n_loops": n_cl,
            "loo_rms_without": rms_without, "loo_rms_with": rms_with}


def slopes_table(curves: pd.DataFrame, cutoffs, flags_at: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per cut-off and part: the measured temperature slope and whether the correction is used.

    helps (step 5b, blocked): leaving out each loop and its two neighbours, the fit with the slope predicts the
    left-out pairs better than without it. helps_one_loop: the same with only the loop left out (step 4c, kept
    for comparison).
    """
    rows = []
    for cut in cutoffs:
        d = loop_pairs(curves, cut, flags_at)
        for part in PARTS:
            unit = "mOhm cm2/K" if part == "HFR" else "V/K"
            one = fit_slope(d["T_used"], d[part], d["loop"])
            blocked = fit_slope(d["T_used"], d[part], d["loop"], block=BLOCK_LOOPS)
            rows.append({"cutoff_h": cut, "part": part, "unit": unit, **one,
                         "blocked_rms_without": blocked["loo_rms_without"], "blocked_rms_with": blocked["loo_rms_with"]})
    t = pd.DataFrame(rows)
    t["t_ratio"] = t["slope"] / t["se"]
    t["clear"] = t["t_ratio"].abs() > MIN_T_RATIO
    t["helps_one_loop"] = t["loo_rms_with"] < t["loo_rms_without"]
    t["helps"] = t["blocked_rms_with"] < t["blocked_rms_without"]
    t["used"] = t["part"].isin(CORRECTABLE) & t["clear"] & t["helps"]
    return t


def to_80(curves: pd.DataFrame, slopes: pd.DataFrame, cutoff_h: float) -> pd.DataFrame:
    """The split curves available before the cut-off, with their parts corrected to 80 °C (that cut-off's slopes)."""
    s = slopes[slopes["cutoff_h"] == cutoff_h].set_index("part")
    c = curves[(curves["reason"] == "ok") & (curves["available_at"] < cutoff_h)]
    out = c[CURVE + ["t", "available_at", "T_used"]].copy()
    out.insert(0, "cutoff_h", cutoff_h)
    dT = c["T_used"] - config.E_REV_T_REF_C
    for part in CORRECTABLE:
        slope = s.loc[part, "slope"] if s.loc[part, "used"] else 0.0
        out[part + "_80"] = c[part] - slope * dT
    out["fixed_80"] = config.E_REV_V
    out["V_80"] = out["fixed_80"] + out["resistance_80"] + out["catalyst_80"] + out["rest_80"]
    out["V_T_80"] = out["fixed_80"] + out["resistance_80"] + out["catalyst_T_80"] + out["rest_T_80"]
    return out.reset_index(drop=True)


def build(readings: pd.DataFrame, curves: pd.DataFrame, flags_at: pd.DataFrame, cutoffs=None):
    """curves_t, the slope table and curves_80 for every cut-off: by default config.CUTOFFS_H and the clean-window
    end, or any list (step 9b).

    flags_at: the event flags as known at each cut-off (step 5b); the slope fits use them and curves_80 carries them.
    It must hold every cut-off: without its snapshot a cut-off's curves would silently count as unflagged.
    """
    cutoffs = flags.cutoff_list(cutoffs)
    missing = sorted(set(cutoffs) - set(flags_at["cutoff_h"]))
    if missing:
        raise ValueError(f"no event flags as known at the cut-offs {missing}: build them with the same list")
    curves_t = add_split_t(curves, readings)
    slopes = slopes_table(curves_t, cutoffs, flags_at)
    curves_80 = pd.concat([to_80(curves_t, slopes, cut) for cut in cutoffs], ignore_index=True)
    curves_80 = curves_80.merge(flags_at, on=["cutoff_h"] + CURVE, how="left", validate="one_to_one")
    return curves_t, slopes, curves_80


def main() -> None:
    print("Reading the outputs of steps 2 and 4b ...")
    readings = pd.read_parquet(config.CHECKUP_PARQUET)
    curves = pd.read_parquet(config.CURVES_PARQUET)
    curves_t, slopes, curves_80 = build(readings, curves, pd.read_parquet(config.FLAGS_AT_PARQUET))
    curves_t.to_parquet(config.CURVES_T_PARQUET, index=False)
    slopes.to_parquet(config.SLOPES_PARQUET, index=False)
    curves_80.to_parquet(config.CURVES_80_PARQUET, index=False)

    r = temperature_used(readings)
    sub = r[r["T_substituted"]]
    print(f"Readings in cold spells: {len(sub):,}; T {sub['T'].min():.1f} to {sub['T'].max():.1f} C replaced by "
          f"{sub['T_used'].min():.1f} to {sub['T_used'].max():.1f} C")
    ok = curves_t[(curves_t["reason"] == "ok") & curves_t["clean"]]
    print(f"E_rev per reading minus constant 1.18 V, {len(ok):,} clean splits (mV, median and 5th to 95th percentile):")
    for part in ["fixed", "catalyst", "rest", "tafel_mV_dec"]:
        d = ok[T_SPLIT_COLS[part]] - ok[part]
        d = d if part == "tafel_mV_dec" else 1000 * d
        unit = "mV/dec" if part == "tafel_mV_dec" else "mV"
        print(f"  {part:<13} {d.median():+7.2f} ({d.quantile(0.05):+.2f} to {d.quantile(0.95):+.2f}) {unit}")
    print("Temperature slopes (consecutive loops; mV/K, HFR in mOhm cm2/K; se clustered by loop):")
    show = slopes.copy()
    volts = show["unit"] == "V/K"
    for col in ["slope", "se", "loo_rms_without", "loo_rms_with", "blocked_rms_without", "blocked_rms_with"]:
        show.loc[volts, col] = show.loc[volts, col] * 1000
    cols = ["cutoff_h", "part", "slope", "se", "t_ratio", "n_pairs", "n_loops", "loo_rms_without", "loo_rms_with",
            "blocked_rms_without", "blocked_rms_with", "helps_one_loop", "helps", "used"]
    print(show[cols].round(3).to_string(index=False))
    print("Rows in curves_80 per cut-off:", curves_80.groupby("cutoff_h").size().to_dict())
    print(f"Saved: {config.CURVES_T_PARQUET}, {config.SLOPES_PARQUET.name} and {config.CURVES_80_PARQUET.name}")


if __name__ == "__main__":
    main()
